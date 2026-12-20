
import os
import pickle
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# определяем корень проекта и загружаем переменные из .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_s3_client():
    aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    s3_endpoint_url = os.getenv(
        "S3_ENDPOINT_URL",
        "https://storage.yandexcloud.net"
    )

    return boto3.client(
        "s3",
        endpoint_url=s3_endpoint_url,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        region_name="ru-central1",
        config=Config(
            connect_timeout=5,
            read_timeout=15,
            retries={
                "max_attempts": 2,
                "mode": "standard",
            },
        ),
    )


def read_data() -> pd.DataFrame:
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    local_path = PROJECT_ROOT / "data" / "prepared" / "listings.csv"

    s3_client = get_s3_client()

    try:
        response = s3_client.get_object(Bucket=bucket, Key=key)
        df = pd.read_csv(response["Body"])

        local_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_path, index=False)

        print(f"Данные загружены из S3: s3://{bucket}/{key}")
        print(f"Локальная копия сохранена: {local_path}")

        return df

    except (BotoCoreError, ClientError, OSError) as exc:
        print(f"S3 недоступен ({exc}). Пробуем локальный файл: {local_path}")

        if not local_path.exists():
            raise FileNotFoundError(
                f"Не удалось загрузить из S3, "
                f"а локальный файл не найден: {local_path}"
            ) from exc

        df = pd.read_csv(local_path)
        print(f"Данные загружены из локального файла: {local_path}")

        return df


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "price",
    group_col: str = "listing_id",
    date_col: str = "snapshot_date",
):
    df = df.copy()

    # 1. Если колонка с датой есть (реальный пайплайн) -> делим по 3 снимкам
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])

        dates = sorted(df[date_col].unique())

        if len(dates) != 3:
            raise ValueError(
                f"Ожидалось 3 даты снимков, получено: {len(dates)}"
            )

        train_date, val_date, test_date = dates

        # Train: первый снимок
        train_df = df[df[date_col] == train_date].copy()
        train_ids = set(train_df[group_col])

        # Validation: второй снимок без объектов из Train
        val_df = df[
            (df[date_col] == val_date) &
            (~df[group_col].isin(train_ids))
        ].copy()

        used_ids = train_ids | set(val_df[group_col])

        # Test: третий снимок без объектов из Train и Validation
        test_df = df[
            (df[date_col] == test_date) &
            (~df[group_col].isin(used_ids))
        ].copy()

        # Признаки и целевая переменная
        X_train = train_df.drop(columns=[target_col, date_col])
        y_train = train_df[target_col]

        X_val = val_df.drop(columns=[target_col, date_col])
        y_val = val_df[target_col]

        X_test = test_df.drop(columns=[target_col, date_col])
        y_test = test_df[target_col]

        # проверяем отсутствие пересечений listing_id
        assert set(X_train[group_col]).isdisjoint(set(X_val[group_col]))
        assert set(X_train[group_col]).isdisjoint(set(X_test[group_col]))
        assert set(X_val[group_col]).isdisjoint(set(X_test[group_col]))

        print("Пересечений listing_id между выборками нет!")
        print(f"Даты: Train={train_date}, Val={val_date}, Test={test_date}")

        print(f"Train: {len(X_train)} объектов")
        print(f"Validation: {len(X_val)} объектов")
        print(f"Test: {len(X_test)} объектов")

        return X_train, X_val, X_test, y_train, y_val, y_test

    # 2. Фолбэк для unit-тестов (где нет snapshot_date) -> случайный сплит (60/20/20)
    print(f"Колонка '{date_col}' отсутствует: используем стандартный train_test_split (60/20/20).")
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline() -> Pipeline:
    num_cols = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
    ]

    cat_cols = [
        "neighbourhood_cleansed",
        "room_type",
        "property_type",
    ]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )),
    ])

    preprocess = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ], remainder="drop")

    return Pipeline([
        ("preprocess", preprocess),
        ("model", LinearRegression()),
    ])


def main():
    print("=== Старт процесса обучения ===")

    # загрузка данных
    df = read_data()
    print(f"Размер датасета до очистки: {df.shape}")

    # удаление полных дубликатов
    rows_before = len(df)
    df = df.drop_duplicates()

    print(f"Размер датасета после очистки: {df.shape}")
    print(f"Удалено полных дубликатов: {rows_before - len(df)}")

    # разделение данных
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)

    # сборка и обучение Pipeline
    pipeline = build_pipeline()

    print("\nОбучение LinearRegression...")
    pipeline.fit(X_train, y_train)

    # оценка на Validation
    val_preds = pipeline.predict(X_val)

    print("\n--- Результаты обучения ---")
    print("Метрики на Validation:")
    print(f"MAE:  {mean_absolute_error(y_val, val_preds):.2f}")
    print(f"RMSE: {mean_squared_error(y_val, val_preds) ** 0.5:.2f}")
    print(f"R²:   {r2_score(y_val, val_preds):.4f}")

    # сохранение Pipeline
    output_dir = PROJECT_ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    print(f"\nPipeline сохранён: {model_path}")
    print(f"Размер файла: {model_path.stat().st_size / 1024:.2f} KB")

    print("\n=== Процесс обучения завершен ===")


if __name__ == "__main__":
    main()
