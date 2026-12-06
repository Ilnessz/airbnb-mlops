\# Airbnb MLOps



Курсовой проект ML/DLOps.



Данные: Inside Airbnb хранятся S3(BUCKET = mlops26-course-bucket,&#x20;



KEY = prepared/listings.csv)



Необходимо установить библиотеку

pip install boto3


Ноутбук `01_read_data.ipynb` открыть в Google Colab, добавить файл `secretkeys.py` с данными `KEY_ID` и `ACCESS_KEY`,затем последовательно запустить все ячейки с кодом.



`secretkeys.py` и локальные данные не включались в Git-репозиторий
2. Обучение модели

01_training.ipynb- ноутбук содержит все этапы от загрузки данных из S3,поиска и удаления  дубликатов,деления на тестовую,обучающаю и валидациоонные выборки, обработка пропусков,выбор лучшей моделей,оценка метрик качества MAE, RMSE и R².

3. Воспроизводимость обучения

02_pipeline.ipynb-ноубук содержит предобработку данных и обучение лучшей модели RandomforestRegressor объединнненных в единый Pipeline.

Для числовых признаков используются:SimpleImputer и StandardScaler, для категориальных:SimpleImputer и OneHotEncoder

Обученный Pipeline сохраняем в model.pkl,в дальнейшем мы его будем использовать для получения предсказания без повторного обучения.

Docker Batch

Обучение модели выполняется автоматически внутри Docker-контейнера.

Структура файлов

train.py-данный файл содержит в себе все этапы от загрузки данных s3,предообработки,деления на тестовую,обучающую и валидационную выборки,обучения на лучшей модели Randomforestregressor,расчета метрик и сокранения в Pipeline.

requirements.txt-содержит версии использованных библиотек.

Dockerfile.train-сборка образа для обучния.

compose.yaml — конфигурация сервиса train и Docker volume.

.dockerignore — исключение ненужных файлов из контекста сборки.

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


