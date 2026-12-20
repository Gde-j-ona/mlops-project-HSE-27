import pytest
from fastapi.testclient import TestClient

# Импортируем экземпляр FastAPI
try:
    from api import app
except ImportError:
    from app import app


def test_predict_endpoint_success():
    """Тест 5: Проверка эндпоинта POST /predict на корректный ответ (200 OK)."""
    payload = {
        "latitude": 55.75,
        "longitude": 37.61,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Center",
        "room_type": "Entire home/apt",
        "property_type": "Apartment",
    }

    # Использование 'with TestClient(app)' запускает события startup и загружает модель в память
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

        assert (
            response.status_code == 200
        ), f"Ошибка сервера: {response.status_code} - {response.text}"

        data = response.json()
        assert (
            "prediction" in data or "price" in data
        ), "В ответе отсутствует ключ prediction/price"

        pred_val = data.get("prediction", data.get("price"))
        assert isinstance(
            pred_val, (int, float)
        ), "Предсказание должно быть числом"