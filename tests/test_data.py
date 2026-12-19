
import pandas as pd
from io import BytesIO
from unittest.mock import Mock
from train import prepare_data,read_s3_csv


def test_prepare_data():
    df=pd.DataFrame({'listing_id': ['1', '1', '1', '2', '2', '3'],
        'snapshot_date':[
            '2026-03-21',
            '2026-03-21',
            '2026-06-19',
            '2026-06-19',
            '2026-09-17',
            '2026-09-17'],'price': [100, 100, 110, 200, 210, 300]})

    train,val,test=prepare_data(df)

    assert len(train)==1
    assert len(val)==1
    assert len(test)==1

    assert train['listing_id'].tolist()==['1']
    assert val['listing_id'].tolist()==['2']
    assert test['listing_id'].tolist()==['3']

    assert pd.api.types.is_datetime64_any_dtype(train['snapshot_date'])


def test_read_s3_csv(monkeypatch):
    monkeypatch.setenv('AWS_ACCESS_KEY_ID','test_key')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY','test_secret')
    monkeypatch.setenv('S3_BUCKET','test-bucket')
    monkeypatch.setenv('S3_KEY','test.csv')

    csv_data=('listing_id,snapshot_date,price\n''001,2026-03-21,100\n''002,2026-06-19,200\n')

    client=Mock()
    client.get_object.return_value={'Body':BytesIO(csv_data.encode('utf-8'))}

    monkeypatch.setattr('train.boto3.client',Mock(return_value=client))

    df=read_s3_csv()

    assert df.shape==(2,3)
    assert df['listing_id'].tolist()==['001','002']
    assert df['price'].tolist()==[100,200]

    client.get_object.assert_called_once_with(Bucket='test-bucket',Key='test.csv')

