# Курсовой проект: создание сервиса прогнозирования стоимости аренды жилья 
---
Студент: Дежина Варвара


## Задача

**ДЗ_1**  
- Тип задачи: регрессия.
- Базовая модель: LinearRegression.
- Предобработка: заполнение пропусков, масштабирование числовых признаков, One-Hot Encoding категориальных признаков.
- Метрики: MAE, RMSE, R².
- Реализация: обучение модели, сохранение Pipeline, Docker Batch и FastAPI.

**ДЗ_2**  
- Проведение экспериментов с различными моделями и гиперпараметрами.
- Выбор модели на основе результатов экспериментов.
- Трекинг экспериментов с помощью MLflow.
- Автоматическое тестирование и CI.
- Разработка аналитического интерфейса на Streamlit.

## Архитектура и компоненты проекта

* **Данные и облако**: Хранение исходного датасета в Yandex Object Storage (S3).
* **ML-пайплайн**: Воспроизводимый `sklearn.pipeline.Pipeline` (предобработка + регрессия).
* **Обучение**: Python-скрипт для пакетного обучения моде
* **Сервисный слой**: FastAPI для обработки инференс-запросов (`POST /predict`).
* **Контейнеризация**: Изоляция сервисов обучения (`train`) и API (`api`) через Docker и Docker Compose.
* **Трекинг экспериментов**: MLflow для логирования параметров, метрик и артефактов.
* **Тестирование**: Модульные и интеграционные тесты с помощью `pytest`.
* **CI/CD**: Автоматическая проверка кода в GitHub Actions при коммитах и Pull Request'ах.
* **Интерфейс аналитики**: Веб-дашборд на Streamlit для визуализации предсказаний.

## Структура репозитория 
```text
.
├── .github/workflows/      # Пайплайны автоматического тестирования (CI)
├── data/                   # Директория для сохранения данных (создается автоматически, добавлена в .gitignore)
│   └── prepared/
│       └── listings.csv    # локальная копия датасета
│
├── notebooks/              # Директория для notebooks
│   ├── 01_training.ipynb   # Исследовательский анализ данных (EDA) и базовое обучение
│   └── 02_pipeline.ipynb   # Воспроизводимый sklearn.Pipeline и сохранение model.pkl
│
├── scripts/                # Директория для сохраненных скриптов
│   └── train.py            # Скрипт пакетного обучения модели
│
├── artifacts/              # Директория для сохраненных артефактов (создается автоматически, добавлена в .gitignor)
│   └── model.pkl           # Обученный пайплайн с моделью LinearRegression
│
├── tests/                  # Директория для тестов 
│
├── .env.example            # Шаблон конфигурации переменных окружения 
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
Источник: Inside Airbnb Лондон 21 марта 2026 года / 19 июня 2026 года / 17 сентября 2026 года.
Файл: s3://mlops26-course-bucket/prepared/listings.csv  
```
S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"
S3_ENDPOINT_URL=https://storage.yandexcloud.net
```
После успешной загрузки из S3 данные сохраняются локально в data/prepared/listings.csv.  
При недоступности S3 используется локальная копия.     


## Ключи доступа прописаны в переменных окружения
необходимо создать в корне репозитория файл .env с переменными    

    AWS_ACCESS_KEY_ID = "..."
    AWS_SECRET_ACCESS_KEY= "..."
    
Файл прописан в .gitignore, для удобства туда же в файл прописаны и S3_BUCKET, S3_KEY, S3_ENDPOINT_URL  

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
 
## Запуск локально 
Запуск всего пайплайна выполняется одной командой из корневой папки проекта:
```bash
python scripts/train.py
```
**Что происходит при запуске:**
    
    Скрипт
        Скачивает датасет из S3.  
        Удаляет полные дубликаты.
        Делит выборку по датам с исключением повторных listing_id.
        Обучает Scikit-Learn Pipeline (Linear Regression + Preprocessor).
        Рассчитывает метрики на Validation.
        Сохраняет артефакт model.pkl в общий Docker Volume ./artifacts.
        
## Запуск контейнеров через Docker Compose 
Запуск всего пайплайна выполняется одной командой из корневой папки проекта:
```bash
docker compose up --build
```
**Что происходит при запуске:**

    Сервис train:
        Скачивает датасет из S3.  
        Удаляет полные дубликаты.
        Делит выборку по датам с исключением повторных listing_id.
        Обучает Scikit-Learn Pipeline (Linear Regression + Preprocessor).
        Рассчитывает метрики на Validation.
        Сохраняет артефакт model.pkl в общий Docker Volume ./artifacts.
        Успешно завершает работу с кодом 0.
    Сервис api:
        Запускается только после успешного завершения train (condition: service_completed_successfully).
        Загружает обученный sklearn Pipeline из artifacts/model.pkl, доступного через общую директорию artifacts, подключённую к контейнеру с помощью bind mount. 
        Принимает входные данные через POST /predict.
        Возвращает предсказанную стоимость аренды в GBP.

**Метрики базовой модели**

| Метрика | Validation |
|:---|---:|
| MAE | 106.23 |
| RMSE | 318.71 |
| R² | 0.2209 |

**Пример использования API**  
После запуска Docker Compose сервис доступен по адресу: http://localhost:8000  
Документация Swagger UI: http://localhost:8000/docs

1. Проверка работоспособности (GET /)
```bash
curl http://localhost:8000/
```
2. Пример запроса POST /predict
```
{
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
}
```

Пример ответа от сервера (200 OK):

HTTP 200 OK:
```
{
  "prediction": 286.91,
  "currency": "GBP"
}
```



*планируется во второй части ДЗ:*
## MLflow
## Тесты
## CI
## Streamlit

