import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import CarFeatures  # noqa: F401  нужен, чтобы pickle загрузился

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
DATA_PATH = BASE_DIR / "data" / "cars_train.csv"

NUM_FEATURES = ["year", "km_driven", "mileage", "engine", "max_power", "torque", "seats"]
CAT_FEATURES = ["fuel", "seller_type", "transmission", "owner"]
ALL_FEATURES = ["name"] + NUM_FEATURES + CAT_FEATURES

st.set_page_config(page_title="Car price predictor", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    return pd.read_csv(url)


def main():
    st.title("Предсказание стоимости автомобиля")
    st.caption("ДЗ №1 по ML (pro): Ridge на инженерных признаках и логарифме цены. R2 на тесте — 0.93.")

    data = load_data()
    bundle = load_bundle()
    model = bundle["pipeline"]
    medians = bundle.get("medians", {})

    page = st.sidebar.radio("Раздел", ["EDA", "Предсказание", "Веса модели"])

    if page == "EDA":
        st.header("EDA: основные графики")
        st.write(f"В обучающей выборке {data.shape[0]} строк и {data.shape[1]} столбцов.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Распределение цены")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(data["selling_price"], bins=50, ax=ax)
            ax.set_xlabel("selling_price")
            st.pyplot(fig)

        with col2:
            st.subheader("Цена vs мощность")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.scatterplot(data=data, x="max_power", y="selling_price", alpha=0.4, ax=ax)
            ax.set_xlabel("max_power, bhp")
            st.pyplot(fig)

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Цена по коробке передач")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(data=data, x="transmission", y="selling_price", ax=ax)
            st.pyplot(fig)

        with col4:
            st.subheader("Средняя цена по топливу")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=data, x="fuel", y="selling_price", estimator="mean", ax=ax)
            st.pyplot(fig)

        st.subheader("Основные статистики")
        st.dataframe(data.describe())

    elif page == "Предсказание":
        st.header("Предсказание цены")
        mode = st.radio("Как подать данные?", ["Ввести вручную", "Загрузить CSV"], horizontal=True)

        if mode == "Ввести вручную":
            with st.form("manual_form"):
                name = st.text_input("Название (марка и модель)", "Maruti Swift Dzire VDI")

                c1, c2, c3 = st.columns(3)
                with c1:
                    year = st.number_input("Год выпуска", 1990, 2025, 2015)
                    km_driven = st.number_input("Пробег, км", 0, 2_000_000, 60_000)
                with c2:
                    mileage = st.number_input("Расход (км/л или км/кг)", 0.0, 50.0, 19.0)
                    engine = st.number_input("Объём двигателя, CC", 500, 4000, 1200)
                with c3:
                    max_power = st.number_input("Мощность, bhp", 20.0, 500.0, 85.0)
                    seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)

                t1, t2 = st.columns(2)
                with t1:
                    torque = st.number_input("Крутящий момент, Н·м", 40, 600, 190)
                with t2:
                    rpm = st.number_input("Обороты макс. момента", 1000, 5000, 2000)

                fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
                seller_type = st.selectbox("Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"])
                transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
                owner = st.selectbox(
                    "Владельцев", ["First Owner", "Second Owner", "Third Owner",
                                   "Fourth & Above Owner", "Test Drive Car"])

                submitted = st.form_submit_button("Предсказать цену")

            if submitted:
                row = pd.DataFrame([{
                    "name": name, "year": year, "km_driven": km_driven,
                    "mileage": mileage, "engine": engine, "max_power": max_power,
                    "torque": f"{torque}Nm@ {rpm}rpm", "seats": seats,
                    "fuel": fuel, "seller_type": seller_type,
                    "transmission": transmission, "owner": owner,
                }])[ALL_FEATURES]
                price = float(np.expm1(model.predict(row)[0]))
                st.success(f"Ожидаемая цена: **{price:,.0f}**")

        else:
            uploaded = st.file_uploader("CSV с признаками объектов", type=["csv"])
            if uploaded is not None:
                try:
                    new_df = pd.read_csv(uploaded)
                    missing = [c for c in ALL_FEATURES if c not in new_df.columns]
                    if missing:
                        st.error(f"В файле не хватает столбцов: {missing}")
                    else:
                        for col, val in medians.items():
                            if col in new_df.columns:
                                new_df[col] = new_df[col].fillna(val)
                        preds = np.expm1(model.predict(new_df[ALL_FEATURES]))
                        out = new_df.copy()
                        out["predicted_price"] = np.round(preds, 0)
                        st.write("Предсказания:")
                        st.dataframe(out)
                        st.download_button(
                            "Скачать результат CSV",
                            out.to_csv(index=False).encode("utf-8"),
                            "predictions.csv",
                            "text/csv",
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Не удалось обработать файл: {exc}")

    else:
        st.header("Веса модели")
        st.write("Коэффициенты обученной Ridge-модели (по модулю — важность признака).")
        pre = model.named_steps["preprocess"]
        reg = model.named_steps["model"]
        names = pre.get_feature_names_out()
        coefs = pd.Series(reg.coef_, index=names).sort_values(key=np.abs, ascending=False)

        top_n = st.slider("Сколько признаков показать", 5, min(30, len(coefs)), 15)
        top = coefs.head(top_n)[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(top) + 1))
        colors = ["#d62728" if v < 0 else "#2ca02c" for v in top.values]
        ax.barh(top.index, top.values, color=colors)
        ax.set_xlabel("Коэффициент (влияние на цену)")
        st.pyplot(fig)
        st.dataframe(coefs.round(1).rename("coefficient"))


if __name__ == "__main__":
    main()
