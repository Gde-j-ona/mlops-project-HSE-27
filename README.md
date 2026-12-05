# Курсовой проект: создание сервиса прогнозирования стоимости аренды жилья 
---
Студент: Дежина Варвара


## Задача

ДЗ_1
Регрессия: логистическая регрессия    
Модель: LinearRegression (baseline)  
Метрики: MAE, RMSE, R2.  

ДЗ_2
Регрессия: *выбирается по метрикам в эеспериментах*  
Модель: *выбирается по метрикам в эеспериментах*  
Метрики: MAE, RMSE, R2. 

## Архитектура и компоненты проекта

* **Данные и облако**: Хранение исходного датасета в Yandex Object Storage (S3).
* **ML-пайплайн**: Воспроизводимый `sklearn.pipeline.Pipeline` (предобработка + регрессия).
* **Сервисный слой**: FastAPI для обработки инференс-запросов (`POST /predict`).
* **Контейнеризация**: Изоляция сервисов обучения (`train`) и API (`api`) через Docker и Docker Compose.
* **Трекинг экспериментов**: MLflow для логирования параметров, метрик и артефактов.
* **Тестирование**: Модульные и интеграционные тесты с помощью `pytest`.
* **CI/CD**: Автоматическая проверка кода в GitHub Actions при коммитах и Pull Request'ах.
* **Интерфейс аналитики**: Веб-дашборд на Streamlit для визуализации предсказаний.

## Структура репозитория 
```text
.
 ├── .github/workflows/    # Пайплайны автоматического тестирования (CI)
 ├── notebooks/            
 │   ├── 01_training.ipynb   # Исследовательский анализ данных (EDA) и базовое обучение
 │   └── 02_pipeline.ipynb   # Воспроизводимый sklearn.Pipeline, сплит 60/20/20 и сохранение model.pkl
 ├── artifacts/              # Директория для сохраненных артефактов (создается автоматически)
 │   └── model.pkl           # Обученный пайплайн с моделью LinearRegression
 ├── .env.example            # Шаблон конфигурации переменных окружения 
 ├── tests/                  # Модульные и интеграционные тесты (pytest)
 ├── train.py                # Скрипт пакетного обучения модели
 ├── main.py                 # Веб-приложение FastAPI
 ├── app.py                  # Дашборд аналитики на Streamlit
 ├── Dockerfile.train        # Инструкция сборки контейнера обучения
 ├── Dockerfile.api          # Инструкция сборки контейнера API
 ├── compose.yaml            # Конфигурация запуска Docker Compose
 ├── .gitignore              # Список исключений для Git (секреты, артефакты, виртуальное окружение)
 ├── requirements.txt        # Список Python-зависимостей
 └── README.md               # Документация проекта
```

## Данные
Источник: Inside Airbnb Лондон снимок за март 2026   
Файл: s3://mlops26-course-bucket/prepared/train.csv  
```
S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"
S3_ENDPOINT_URL=https://storage.yandexcloud.net
```
      
## Ключи доступа прописаны в переменных окружения
необходимо создать в корне репозитория файл .env с переменными    

    KEY_ID = "..."
    ACCESS_KEY= "..."
    
Файл прописан в .gitignore, для удобства туда же прописаны и S3_BUCKET, S3_KEY, S3_ENDPOINT_URL  

см. пример в .env.example

## Переменные окружения 
Для работы с S3 необходимы ключи:
  * `AWS_SECRET_ACCESS_KEY`  
  * `AWS_ACCESS_KEY_ID`  
  * `S3_ENDPOINT_URL`

## Ноутбуки

* 01_training.ipynb:   чтение данных, EDA, линейная регрессия
* 02_pipeline.ipynb:   объединение в Pipeline (ColumnTransformer + модель), сохранение в artifacts/model.pkl, проверка и  финальная оценка на test
* 03_mlflow.ipynb:     *планируется во второй части ДЗ*


## Установка зависимостей
```bash
pip install -r requirements.txt
```
 
## Запуск контейнеров через Docker Compose 
Запуск всего пайплайна выполняется одной командой из корневой папки проекта:
```bash
docker compose up --build
```
**Что происходит при запуске:**

    Сервис train:
        Скачивает датасет из S3.
        Делит выборку (60/20/20) с сохранением групп по listing_id.
        Обучает Scikit-Learn Pipeline (Linear Regression + Preprocessor).
        Сохраняет артефакт model.pkl в общий Docker Volume ./artifacts.
        Успешно завершает работу с кодом 0.
    Сервис api:
        Запускается только после успешного завершения train (condition: service_completed_successfully).
        Загружает model.pkl из общего Volume.
        Поднимает Uvicorn-сервер на порту 8000.

**Пример использования API**  
Сервис доступен по адресу: http://localhost:8000  
Документация Swagger UI: http://localhost:8000/docs

1. Проверка работоспособности (GET /)
```bash
curl http://localhost:8000/
```
2. Запрос на предсказание (POST /predict)   
Пример с помощью cURL (Linux / macOS / Git Bash):
```
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
   "latitude": 51.5074,
  "longitude": -0.1278,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Westminster",
  "room_type": "Entire home/apt",
  "property_type": "Entire rental unit"
}'
```

Пример ответа от сервера (200 OK):
```
{
  "prediction": 299.09,
  "currency": "GBP"
}
```



*планируется во второй части ДЗ:*
## MLflow
## Тесты
## CI
## Streamlit

