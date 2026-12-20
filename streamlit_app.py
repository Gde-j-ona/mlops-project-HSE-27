import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# Настройка страницы
st.set_page_config(
    page_title="Airbnb Price Predictor", page_icon="🏠", layout="wide"
)

st.title("🏠 Прогнозирование стоимости аренды жилья (Airbnb)")
st.markdown(
    "Интерактивный дашборд для оценки стоимости жилья с использованием обученной модели **Ridge Regression**."
)


# 1. Загрузка модели
@st.cache_resource
def load_model():
    model_path = os.path.join("artifacts", "model.pkl")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None


model = load_model()

if model is None:
    st.warning(
        "⚠️ Файл модели `artifacts/model.pkl` не найден. Пожалуйста, запустите `python train.py` для обучения."
    )

# 2. Боковая панель: Ввод параметров
st.sidebar.header("📊 Параметры объекта")

neighbourhood = st.sidebar.selectbox(
    "Район (Neighbourhood)",
    options=[
        "Center",
        "North",
        "South",
        "East",
        "West",
        "Downtown",
        "Suburbs",
    ],
    index=0,
)

room_type = st.sidebar.selectbox(
    "Тип комнаты (Room Type)",
    options=[
        "Entire home/apt",
        "Private room",
        "Shared room",
        "Hotel room",
    ],
    index=0,
)

property_type = st.sidebar.selectbox(
    "Тип недвижимости (Property Type)",
    options=["Apartment", "House", "Condo", "Loft", "Townhouse"],
    index=0,
)

accommodates = st.sidebar.slider("Количество гостей", 1, 16, 2)
bedrooms = st.sidebar.slider("Количество спален", 0, 10, 1)
beds = st.sidebar.slider("Количество кроватей", 1, 10, 1)
bathrooms = st.sidebar.slider("Количество ванных комнат", 0.5, 5.0, 1.0, 0.5)
minimum_nights = st.sidebar.number_input(
    "Мин. ночей проживания", min_value=1, max_value=30, value=2
)

latitude = st.sidebar.number_input(
    "Широта (Latitude)", value=55.75, format="%.4f"
)
longitude = st.sidebar.number_input(
    "Долгота (Longitude)", value=37.61, format="%.4f"
)

# 3. Главная область: Вкладки
tab1, tab2 = st.tabs(["🔮 Расчет стоимости", "📊 Аналитика"])

with tab1:
    st.subheader("Характеристики выбранного объекта")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.write(f"**Тип жилья:** {room_type}")
        st.write(f"**Тип недвижимости:** {property_type}")
        st.write(f"**Район:** {neighbourhood}")
    with col2:
        st.write(f"**Гостей:** {accommodates}")
        st.write(f"**Спален:** {bedrooms}")
        st.write(f"**Кроватей:** {beds}")
    with col3:
        st.write(f"**Ванных комнат:** {bathrooms}")
        st.write(f"**Мин. ночей:** {minimum_nights}")

    st.markdown("---")

    if st.button("🚀 Рассчитать стоимость", type="primary"):
        if model is not None:
            input_df = pd.DataFrame(
                [
                    {
                        "latitude": latitude,
                        "longitude": longitude,
                        "accommodates": accommodates,
                        "bathrooms": bathrooms,
                        "bedrooms": bedrooms,
                        "beds": beds,
                        "minimum_nights": minimum_nights,
                        "neighbourhood_cleansed": neighbourhood,
                        "room_type": room_type,
                        "property_type": property_type,
                    }
                ]
            )

            predicted_price = model.predict(input_df)[0]
            predicted_price = max(0.0, float(predicted_price))

            st.success("Расчет успешно выполнен!")
            st.metric(
                label="Прогнозируемая цена за ночь",
                value=f"£{predicted_price:.2f}",
            )
        else:
            st.error("Ошибка: модель не загружена.")

with tab2:
    st.subheader("Визуализация факторов ценообразования")

    np.random.seed(42)
    sample_prices = np.random.exponential(scale=150, size=500) + 50

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    sns.histplot(sample_prices, kde=True, ax=ax[0], color="skyblue")
    ax[0].set_title("Распределение цен на жилье")
    ax[0].set_xlabel("Цена (£)")

    sns.boxplot(
        x=["Entire home"] * 250 + ["Private room"] * 250,
        y=sample_prices,
        ax=ax[1],
        palette="Set2",
    )
    ax[1].set_title("Зависимость цены от типа комнаты")
    ax[1].set_ylabel("Цена (£)")

    st.pyplot(fig)