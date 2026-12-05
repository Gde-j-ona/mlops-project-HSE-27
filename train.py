import os
import pickle
from pathlib import Path
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Подгружаем переменные из .env при локальном запуске
load_dotenv()


def get_s3_client():
    aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    s3_endpoint_url = os.getenv(
        "S3_ENDPOINT_URL", "https://storage.yandexcloud.net"
    )

    return boto3.client(
        "s3",
        endpoint_url=s3_endpoint_url,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        region_name="ru-central1",
    )


def read_data() -> pd.DataFrame:
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/train.csv")
    local_path = Path(os.getenv("LOCAL_DATA_PATH", "data/prepared/train.csv"))

    s3_client = get_s3_client()

    try:
        response = s3_client.get_object(Bucket=bucket, Key=key)
        df = pd.read_csv(response["Body"])
        print(f"Данные успешно загружены из S3: s3://{bucket}/{key}")
        return df
    except (BotoCoreError, ClientError, OSError) as exc:
        print(f"S3 недоступен ({exc}). Пробуем локальный файл: {local_path}")
        if not local_path.exists():
            raise FileNotFoundError(
                f"Не удалось загрузить из S3 и локальный файл не найден: {local_path}"
            ) from exc
        df = pd.read_csv(local_path)
        print(f"Данные загружены из локального файла: {local_path}")
        return df


def split_dataset(df: pd.DataFrame):
    target_col = "price"
    group_col = "listing_id"

    X = df.drop(columns=[target_col])
    y = df[target_col]

    is_unique = X[group_col].nunique() == len(X)

    if is_unique:
        print("Все listing_id уникальны: используем случайный сплит (60/20/20).")
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=42
        )
    else:
        print("Найдены повторы по listing_id: используем GroupShuffleSplit.")
        groups = X[group_col]

        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        temp_idx, test_idx = next(gss_test.split(X, y, groups=groups))

        X_temp, y_temp = X.iloc[temp_idx], y.iloc[temp_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        groups_temp = groups.iloc[temp_idx]
        gss_val = GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=42
        )
        train_idx, val_idx = next(
            gss_val.split(X_temp, y_temp, groups=groups_temp)
        )

        X_train, y_train = X_temp.iloc[train_idx], y_temp.iloc[train_idx]
        X_val, y_val = X_temp.iloc[val_idx], y_temp.iloc[val_idx]

    if "snapshot_date" in X_train.columns:
        X_train = X_train.drop(columns=["snapshot_date"])
        X_val = X_val.drop(columns=["snapshot_date"])
        X_test = X_test.drop(columns=["snapshot_date"])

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
    cat_cols = ["neighbourhood_cleansed", "room_type", "property_type"]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def main():
    print("=== Старт процесса обучения (Batch Train) ===")

    # 1. Чтение данных
    df = read_data()

    # 2. Разделение выборки
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)

    # 3. Сборка и обучение Пайплайна
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # 4. Валидация и оценка
    val_preds = pipeline.predict(X_val)
    test_preds = pipeline.predict(X_test)

    print("\n--- Результаты обучения ---")
    print(f"VAL  MAE: {mean_absolute_error(y_val, val_preds):.2f} | R2: {r2_score(y_val, val_preds):.4f}")
    print(
        f"TEST MAE: {mean_absolute_error(y_test, test_preds):.2f} | R2: {r2_score(y_test, test_preds):.4f}"
    )

    # 5. Сохранение артефакта
    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"\nМодель успешно сохранена в: {model_path.resolve()}")
    print("=== Процесс обучения завершен с кодом 0 ===")


if __name__ == "__main__":
    main()
