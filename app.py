"""Streamlit interface for the saved Dubai delivery-time model."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("delivery_time_model.joblib")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train the model or deploy the saved model alongside app.py."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Dubai Delivery Time Predictor", layout="wide")
st.title("Dubai Food Delivery Time Predictor")
st.write("Upload a CSV with order-time features to estimate delivery time in minutes.")

uploaded_file = st.file_uploader("Order features CSV", type=["csv"])
if uploaded_file is not None:
    orders = pd.read_csv(uploaded_file)
    if orders.empty:
        st.error("The uploaded CSV contains no rows.")
    else:
        try:
            model = load_model()
            predictions = model.predict(orders)
            result = orders.copy()
            result["predicted_delivery_time_min"] = predictions
            st.metric("Orders scored", len(result))
            st.dataframe(result, use_container_width=True)
            st.download_button(
                "Download predictions",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="delivery_time_predictions.csv",
                mime="text/csv",
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            st.error(f"Could not generate predictions: {exc}")
