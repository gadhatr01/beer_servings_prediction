from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

MODEL_PATH = Path("best_model.joblib")
SCALER_PATH = Path("scaler.joblib")
METRICS_PATH = Path("model_metrics.json")

st.set_page_config(page_title="Beer Servings Predictor", layout="wide")
st.title("Beer Servings Prediction")
st.write("Enter the relevant beverage statistics to estimate beer servings.")

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error("Training artifacts are missing. Run the training script first.")
    st.stop()

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(SCALER_PATH)

with METRICS_PATH.open("r", encoding="utf-8") as handle:
    metrics = json.load(handle)

st.subheader("Model performance")
metric_name = st.selectbox("Choose metric", ["rmse", "mae", "r2"])
metric_values = {name: values[metric_name] for name, values in metrics.items()}

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(metric_values.keys(), metric_values.values(), color=["#4C78A8", "#F58518", "#54A24B"])
ax.set_title(f"{metric_name.upper()} comparison across models")
ax.set_ylabel(metric_name.upper())
ax.set_xlabel("Model")
ax.tick_params(axis="x", rotation=20)

st.pyplot(fig)

st.subheader("Input features")
spirit_servings = st.number_input("Spirit servings", min_value=0.0, value=50.0)
wine_servings = st.number_input("Wine servings", min_value=0.0, value=20.0)
total_litres_of_pure_alcohol = st.number_input("Total litres of pure alcohol", min_value=0.0, value=4.0)

if st.button("Predict"):
    input_df = pd.DataFrame(
        [
            {
                "spirit_servings": spirit_servings,
                "wine_servings": wine_servings,
                "total_litres_of_pure_alcohol": total_litres_of_pure_alcohol,
            }
        ]
    )
    processed = preprocessor.transform(input_df)
    prediction = model.predict(processed)[0]
    st.success(f"Estimated beer servings: {prediction:.2f}")
