import os
import pickle
from unittest.mock import patch
from botocore.exceptions import BotoCoreError
import numpy as np
import pandas as pd
import pytest
from train import build_pipeline, read_data, split_dataset


@pytest.fixture
def sample_data():
    """Фикстура: искусственный датасет для изолированного тестирования."""
    data = {
        "listing_id": list(range(1, 11)),
        "price": [
            100.0,
            150.0,
            200.0,
            250.0,
            300.0,
            350.0,
            400.0,
            450.0,
            500.0,
            550.0,
        ],
        "latitude": [55.7] * 10,
        "longitude": [37.6] * 10,
        "accommodates": [4] * 10,
        "bathrooms": [1.0] * 10,
        "bedrooms": [5] * 10,
        "beds": [5] * 10,
        "minimum_nights": [4] * 10,
        "neighbourhood_cleansed": ["Center"] * 10,
        "room_type": ["Entire home/apt"] * 10,
        "property_type": ["Apartment"] * 10,
    }
    return pd.DataFrame(data)


# 1. Тест чтения данных с переключением на локальный файл (Fallback)
def test_read_data_fallback(tmp_path, monkeypatch, sample_data):
    """Тест 1: Проверка чтения данных из локального файла при недоступности S3."""
    # Создаем временный CSV-файл
    csv_path = tmp_path / "test_train.csv"
    sample_data.to_csv(csv_path, index=False)

    # Переопределяем путь к локальному файлу через подмену переменной окружения
    monkeypatch.setenv("LOCAL_DATA_PATH", str(csv_path))

    # Симулируем ошибку подключения к S3, чтобы сработал fallback
    with patch("train.get_s3_client") as mock_s3:
        mock_s3.return_value.get_object.side_effect = BotoCoreError()

        # Вызываем функцию чтения
        df = read_data()

        # Проверяем, что данные успешно прочитаны из файла
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10
        assert "price" in df.columns


# 2. Тест разделения выборок (GroupSplit / Train-Val-Test)
def test_split_dataset_dimensions(sample_data):
    """Тест 2: Проверка сплита выборки на Train (60%), Val (20%) и Test (20%)."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(sample_data)

    assert (
        len(X_train) + len(X_val) + len(X_test) == 10
    ), "Общее число строк не совпадает"
    assert "price" not in X_train.columns, "Целевая переменная 'price' осталась в X"
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)


# 3. Тест сборки и обучения Пайплайна
def test_build_pipeline_fit_predict(sample_data):
    """Тест 3: Проверка сборки Пайплайна, обучения и генерации предсказаний."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(sample_data)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_val)

    assert len(preds) == len(X_val)
    assert isinstance(preds, np.ndarray)


# 4. Тест сериализации и сохранения модели (.pkl)
def test_model_serialization(tmp_path, sample_data):
    """Тест 4: Проверка сохранения (pickle.dump) и десериализации (pickle.load) модели."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(sample_data)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    original_preds = pipeline.predict(X_val)

    model_file = tmp_path / "test_model.pkl"

    with open(model_file, "wb") as f:
        pickle.dump(pipeline, f)

    with open(model_file, "rb") as f:
        loaded_pipeline = pickle.load(f)

    loaded_preds = loaded_pipeline.predict(X_val)

    np.testing.assert_array_almost_equal(
        original_preds, loaded_preds, decimal=5
    )