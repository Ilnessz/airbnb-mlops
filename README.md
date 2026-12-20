Airbnb MLOps



Курсовой проект ML/DLOps.


Задача:прогноз стоимости аренды жилья на основе данных Inside Airbnb

Данные: Inside Airbnb хранятся S3(BUCKET = mlops26-course-bucket,&#x20;

KEY = prepared/listings.csv)



Необходимо установить библиотеку

pip install boto3


Ноутбук `01_read_data.ipynb` открыть в Google Colab, добавить файл `secretkeys.py` с данными `KEY_ID` и `ACCESS_KEY`,затем последовательно запустить все ячейки с кодом.



`secretkeys.py` и локальные данные не включались в Git-репозиторий
2. Обучение модели

'01_training.ipynb'- ноутбук содержит все этапы от загрузки данных из S3,поиска и удаления  дубликатов,деления на тестовую,обучающаю и валидациоонные выборки, обработка пропусков,выбор лучшей моделей,оценка метрик качества MAE, RMSE и R².

3. Воспроизводимость обучения

'02_pipeline.ipynb'-ноубук содержит предобработку данных и обучение лучшей модели RandomforestRegressor объединнненных в единый Pipeline.

Для числовых признаков используются:SimpleImputer и StandardScaler,а для категориальных:SimpleImputer и OneHotEncoder

Обученный Pipeline сохраняем в model.pkl,в дальнейшем мы его будем использовать для получения предсказания без повторного обучения.

Docker Batch

Обучение модели выполняется автоматически внутри Docker-контейнера.

Структура файлов

'train.py'-данный файл содержит в себе все этапы от загрузки данных s3,предообработки,деления на тестовую,обучающую и валидационную выборки,обучения на лучшей модели Randomforestregressor,расчета метрик и сокранения в Pipeline.

'requirements.txt'-содержит версии использованных библиотек.

'Dockerfile.train'-сборка образа для обучния.

'compose.yaml'— конфигурация сервиса train и Docker volume.

'.dockerignore'— исключение ненужных файлов из контекста сборки.

Для подключения к S3 необходимо создать файл .env:

AWS_ACCESS_KEY_ID=REPLACE_ME
AWS_SECRET_ACCESS_KEY=REPLACE_ME
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv

Вместо REPLACE_ME необходимо будет указать ключи доступа,однако файл .env будет исключён из Git и контекста сборки Docker.

Необходимо будет установить  и запустить Docker Desktop.

docker compose up --build

Контейнер будет автоматически загружать данные из S3,обучаь Pipeline, рассчитывать метрики и сохранять модель в /artifacts/model.pkl.

Модель сохраняется в model_volume.

После успешного обучения контейнер завершается с кодом 0.

Проверка результата

docker compose ps -a
docker volume ls
docker compose run --rm --no-deps train ls -lh /artifacts


5. Docker API и Docker Compose

`app.py`-представляет fast api приложение,в котором при запуске api мы загружаем полученный pipeline,проверяем входные данные и получаем предскания через POST /predict.

`Dockerfile.api`-представляет собой сборку образа для API.

`compose.yaml`-добавила сервис api.

api загружает готовую модель из /artifacts/model.pkl без повторного обучения

Для запуска необходимо выполнить:

```bash
docker compose up --build
```

Проверка состояния контейнеров:

```bash
docker compose ps -a
```

Пример HTTP-запроса:

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Результат запроса — HTTP 200 OK:

```json
{"price":272.90163054528654}
```
ДЗ 2
MLFLOW

03_mlflow.ipynb-ноутбук в котором хранится Pipeline и результаты экспериментов в MLflow.

Для запуска нужно установить библиотеки(они добавлены в начало ноутбука)

pip install mlflow==3.5.1 sqlalchemy==2.0.44

В ходе задания были проведены два эксперименты с RandomForest max_depth=8 и max_depth=12.
Сравнение гиперпараметров и метрик выполнено с помощью mlflow.search_runs()

Эксперименты хранятся локально в mlflow.db


Тестирование

Тесты находятся в директории tests

`test_data.py`-тестирование чтения и подготовки данных
`test_pipeline.py'-тестирование Pipeline содежащего преобразованияи предсказания
`test_api.py`-тестирование POST/predict через FastAPI TestClient

Тесты выполняются на небьольших данных с использованием mock-объектов,без реального доступа к S3, полного обучения модели и запуска Docker.

Результат локального тестировани-я6 passed.

CI
Workflow находится в `tests.yml`.

При каждом push и pull request будут выполняться:

1.получение кода репозитория;
2.установка вермий Python 3.13;
3.установка зависимостей из requirements.txt;
4.запуск тестов командой `python -m pytest -q`.



Streamlit

Для сравнения используется две выборки:
`baseline.csv`-валидационная выборка
`new.csv`-тестовая выборка

В CSV содержатся  фактические цены и предсказанные цены

В Streamlit приложении я для начала загружаю CSV,затем вывожу описательные статисики,а также количество объектов,среднюю и медианную цену,сравнениваю распределелние предсказаний,строю графики реальных и предсказанных цен

Для запуска приложения вводим 

`python -m streamlit run streamlit_app.py`

