from contextlib import asynccontextmanager
from pathlib import Path
import pickle

from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# Путь к сохраненному пайплайну
MODEL_PATH = Path("artifacts/model.pkl")

# Глобальная переменная для хранения загруженной модели
model_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузка модели при старте приложения."""
    global model_pipeline
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Файл модели не найден по пути: {MODEL_PATH.resolve()}"
        )

    with open(MODEL_PATH, "rb") as f:
        model_pipeline = pickle.load(f)

    print(
        f"Успешно загружена обученная модель из {MODEL_PATH.resolve()}"
    )
    yield


app = FastAPI(
    title="Rental Price Prediction API",
    description="API для прогнозирования стоимости аренды жилья на базе scikit-learn",
    version="1.0.0",
    lifespan=lifespan,
)


# Схема входных данных для Pydantic
class ListingFeatures(BaseModel):
    latitude: float = Field(..., example=51.5074)
    longitude: float = Field(..., example=-0.1278)
    accommodates: int = Field(..., example=2)
    bathrooms: float = Field(..., example=1.0)
    bedrooms: float = Field(..., example=1.0)
    beds: float = Field(..., example=1.0)
    minimum_nights: int = Field(..., example=2)
    neighbourhood_cleansed: str = Field(..., example="Westminster")
    room_type: str = Field(..., example="Entire home/apt")
    property_type: str = Field(..., example="Entire rental unit")


@app.get("/")
def read_root():
    return {
        "status": "ok",
        "message": "Rental Price Prediction API is up and running!",
    }


@app.post("/predict")
def predict(features: ListingFeatures):
    if model_pipeline is None:
        raise HTTPException(
            status_code=500, detail="Модель не загружена в память сервиса."
        )

    # 1. Преобразуем входной объект Pydantic в DataFrame из одной строки
    input_data = pd.DataFrame([features.model_dump()])

    # 2. Делаем предсказание через обученный sklearn.Pipeline
    prediction = model_pipeline.predict(input_data)[0]

    # 3. Возвращаем результат
    return {
        "prediction": round(float(prediction), 2),
        "currency": "GBP",
    }



app = FastAPI(
    title="Rental Price Prediction API",
    description="API для прогнозирования стоимости аренды жилья на базе scikit-learn",
    version="1.0.0",
    lifespan=lifespan,
)


# Схема входных данных для Pydantic
class ListingFeatures(BaseModel):
    latitude: float = Field(..., example=51.5074)
    longitude: float = Field(..., example=-0.1278)
    accommodates: int = Field(..., example=2)
    bathrooms: float = Field(..., example=1.0)
    bedrooms: float = Field(..., example=1.0)
    beds: float = Field(..., example=1.0)
    minimum_nights: int = Field(..., example=2)
    neighbourhood_cleansed: str = Field(..., example="Westminster")
    room_type: str = Field(..., example="Entire home/apt")
    property_type: str = Field(..., example="Entire rental unit")


@app.get("/")
def read_root():
    return {
        "status": "ok",
        "message": "Rental Price Prediction API is up and running!",
    }


@app.post("/predict")
def predict(features: ListingFeatures):
    if model_pipeline is None:
        raise HTTPException(
            status_code=500, detail="Модель не загружена в память сервиса."
        )

    # 1. Преобразуем входной объект Pydantic в DataFrame из одной строки
    input_data = pd.DataFrame([features.model_dump()])

    # 2. Делаем предсказание через обученный sklearn.Pipeline
    prediction = model_pipeline.predict(input_data)[0]

    # 3. Возвращаем результат
    return {
        "prediction": round(float(prediction), 2),
        "currency": "GBP",
    }
