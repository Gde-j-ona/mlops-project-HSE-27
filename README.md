# Курсовой проект: создание сервиса прогнозирования стоимости аренды жилья 
---
Студент: Дежина Варвара


## Задача

Регрессия: ___    
Модель: ___  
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
 ├── notebooks/            # Исследовательские Jupyter-ноутбуки (01_training, 02_pipeline, 03_mlflow)
 ├── tests/                # Модульные и интеграционные тесты (pytest)
 ├── train.py              # Скрипт пакетного обучения модели
 ├── main.py               # Веб-приложение FastAPI
 ├── app.py                # Дашборд аналитики на Streamlit
 ├── Dockerfile.train      # Инструкция сборки контейнера обучения
 ├── Dockerfile.api        # Инструкция сборки контейнера API
 ├── compose.yaml          # Конфигурация запуска Docker Compose
 ├── requirements.txt      # Список Python-зависимостей
 └── README.md             # Документация проекта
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
необходимо создать в корне репозитория файл .env с двумя переменными    

    KEY_ID = "..."
    ACCESS_KEY= "..."
    
Файл прописан в .gitignore, для удобства туда же прописаны и S3_BUCKET, S3_KEY, S3_ENDPOINT_URL 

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

*планируется во второй части ДЗ:*
## MLflow
## Тесты
## CI
## Streamlit

