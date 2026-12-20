
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Airbnb dashboar', layout='wide')
st.title('Анализ предсказаний Airbnb')

baseline_file=st.file_uploader("Базовая выборка", type=["csv"])
new_file=st.file_uploader("Новая выборка", type=["csv"])

try:
    baseline=pd.read_csv(baseline_file if baseline_file is not None else "predictions/baseline.csv")
    new=pd.read_csv(new_file if new_file is not None else "predictions/new.csv")
except(ValueError, UnicodeError, pd.errors.ParserError, OSError) as error:
    st.error(f'Не удалось прочитать CSV: {error}')
    st.stop()

for df in [baseline, new]:
    if df.empty:
        st.warning('В таблице нет строк')
        st.stop()

    if 'prediction' not in df.columns:
        st.error('Отсутствует столбец prediction')
        st.stop()

    if not pd.api.types.is_numeric_dtype(df['prediction']) or not np.isfinite(df["prediction"]).all():
        st.error('Предсказания должны быть конечными числами')
        st.stop()

st.subheader('Основные показатели')

left,right=st.columns(2)

with left:
    st.subheader('Базовая выборка')
    st.metric('Объекты', len(baseline))
    st.metric('Средняя цена', f"{baseline['prediction'].mean():.2f}")
    st.metric('Медианная цена', f"{baseline['prediction'].median():.2f}")

with right:
    st.subheader('Новая выборка')
    st.metric('Объекты', len(new))
    st.metric('Средняя цена', f"{new['prediction'].mean():.2f}")
    st.metric('Медианная цена', f"{new['prediction'].median():.2f}")

st.subheader('Описательная статистика')

stats = pd.DataFrame({
    'Baseline':baseline['prediction'].describe(),
    'New':new['prediction'].describe()})

st.dataframe(stats)

st.subheader('Сравнение распределений предсказаний')

predictions=pd.concat([baseline['prediction'],new['prediction']])
bins=pd.cut(predictions,bins=10,retbins=True)[1]

hist=pd.DataFrame({
    'Baseline':pd.cut(baseline['prediction'],bins,include_lowest=True).value_counts(normalize=True, sort=False),
    'New': pd.cut(new['prediction'],bins,include_lowest=True).value_counts(normalize=True, sort=False)})

hist.index=hist.index.astype(str)
st.bar_chart(hist,stack=False)

st.subheader('Реальные и предсказанные цены')

results=pd.concat([
    baseline.assign(sample='Baseline'),
    new.assign(sample='New')],ignore_index=True)

if 'actual' in baseline.columns and 'actual' in new.columns:
    st.scatter_chart(results, x='actual', y='prediction',color='sample')
else:
    st.scatter_chart(results.reset_index(),x="index",y="prediction",color="sample")

st.subheader('Предсказания')
st.dataframe(results)

