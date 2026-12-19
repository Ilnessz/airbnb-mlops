
import os
import pickle
from pathlib import Path
import boto3
import argparse
import numpy as np
import pandas as pd
from botocore.config import Config
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def read_s3_csv():
    required = [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "S3_BUCKET",
        "S3_KEY"
    ]
    missing = [
        key for key in required
        if not os.getenv(key) or os.environ[key] == "REPLACE_ME"
    ]
    if missing:
        raise ValueError('Заполните .env: ' + ', '.join(missing))

    client = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL') or None,
        region_name=os.getenv('AWS_DEFAULT_REGION','ru-central1'),
        config=Config(
            connect_timeout=10,
            read_timeout=30,
            retries={'max_attempts':2}),)

    response = client.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"])

    with response['Body'] as body:
        return pd.read_csv(body,dtype={'listing_id':'string'})


def prepare_data(df_s3):
    print('Размер исходной таблицы',df_s3.shape)
    df=df_s3.drop_duplicates().copy()
    print('Размер после удаления дубликатов',df.shape)
    df['snapshot_date']=pd.to_datetime(df['snapshot_date'])

    march=set(df.loc[df['snapshot_date']=='2026-03-21','listing_id'])
    june=set(df.loc[df['snapshot_date']=='2026-06-19','listing_id'])

    train=df[df['snapshot_date']=='2026-03-21'].copy()
    val=df[df['snapshot_date']=='2026-06-19'].copy()
    val=val[val['listing_id'].isin(march)==False]
    test=df[df['snapshot_date']=='2026-09-17'].copy()
    test=test[test['listing_id'].isin(march | june)==False]

    print('Train:',train.shape)
    print('Validation:',val.shape)
    print('Test:',test.shape)

    assert set(train['listing_id']).isdisjoint(val['listing_id'])
    assert set(train['listing_id']).isdisjoint(test['listing_id'])
    assert set(val['listing_id']).isdisjoint(test['listing_id'])
    assert train['listing_id'].is_unique
    assert val['listing_id'].is_unique
    assert test['listing_id'].is_unique

    return train,val,test


def build_pipeline(X_train):
    numeric_columns=X_train.select_dtypes(include='number').columns.tolist()
    category_columns=X_train.select_dtypes(include='object').columns.tolist()

    print('Числовые признаки:',numeric_columns)
    print('Категориальные признаки:',category_columns)

    numeric_pipeline=Pipeline([('fill',SimpleImputer(strategy='median')),
        ('scale',StandardScaler())])

    categorical_pipeline=Pipeline([
        ('fill',SimpleImputer(strategy='constant',fill_value='missing')),
        ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])

    preprocessor=ColumnTransformer([
        ('numbers',numeric_pipeline,numeric_columns),
        ('category',categorical_pipeline,category_columns)],remainder='drop')

    final_pipeline=Pipeline([('prepare',preprocessor),
        ('model',RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=-1))])

    return final_pipeline


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',default='/artifacts')
    args=parser.parse_args()

    df_s3=read_s3_csv()
    train,val,test=prepare_data(df_s3)

    X_train=train.drop(columns=['listing_id','snapshot_date','price'])
    y_train=train['price']
    X_val=val.drop(columns=['listing_id','snapshot_date','price'])
    y_val=val['price']
    X_test=test.drop(columns=['listing_id','snapshot_date','price'])
    y_test=test['price']

    final_pipeline=build_pipeline(X_train)
    final_pipeline.fit(X_train, y_train)

    y_val_pred=final_pipeline.predict(X_val)
    mae_val=mean_absolute_error(y_val, y_val_pred)
    rmse_val=np.sqrt(mean_squared_error(y_val, y_val_pred))
    r2_val=r2_score(y_val, y_val_pred)

    print('Validation:')
    print(f'MAE:{mae_val:.4f}')
    print(f'RMSE:{rmse_val:.4f}')
    print(f'R2:{r2_val:.4f}')

    y_test_pred=final_pipeline.predict(X_test)
    mae_test=mean_absolute_error(y_test, y_test_pred)
    rmse_test=np.sqrt(mean_squared_error(y_test, y_test_pred))
    r2_test=r2_score(y_test, y_test_pred)

    print('Test:')
    print(f'MAE: {mae_test:.4f}')
    print(f'RMSE: {rmse_test:.4f}')
    print(f'R2: {r2_test:.4f}')

    output=Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with (output/'model.pkl').open('wb') as file:
        pickle.dump(final_pipeline, file)

    print(f"Модель сохранена {output / 'model.pkl'}")


if __name__=='__main__':
    main()
