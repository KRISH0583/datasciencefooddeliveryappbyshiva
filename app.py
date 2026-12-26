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
st.write("Enter the order details to estimate its delivery time. No CSV upload is needed.")

with st.form("delivery_prediction_form"):
    left, right = st.columns(2)
    with left:
        area = st.selectbox(
            "Delivery area",
            [
                "Al Barsha",
                "Business Bay",
                "Deira",
                "Downtown Dubai",
                "Dubai Marina",
                "Dubai Silicon Oasis",
                "Jumeirah",
                "Jumeirah Village Circle",
            ],
        )
        food_type = st.selectbox(
            "Food type",
            [
                "Burgers",
                "Desserts",
                "Fried chicken",
                "Grills",
                "Pizza",
                "Salads",
                "Sandwiches",
                "Seafood",
            ],
        )
        time_of_day = st.selectbox(
            "Time of day", ["Morning", "Lunch", "Afternoon", "Evening", "Late night"]
        )
        distance_km = st.number_input(
            "Delivery distance (km)", min_value=0.1, max_value=100.0, value=4.0, step=0.1
        )
    with right:
        items_in_order = st.number_input(
            "Number of items", min_value=1, max_value=9, value=2, step=1
        )
        traffic_level = st.selectbox("Traffic", ["Low", "Medium", "High"])
        weather = st.selectbox(
            "Weather", ["Clear", "Extreme heat", "Sandstorm", "Rain", "Fog"]
        )
        vehicle_type = st.selectbox("Delivery vehicle", ["Motorbike", "Car", "Bicycle"])

    submitted = st.form_submit_button("Estimate delivery time", type="primary")

if submitted:
    order = pd.DataFrame(
        [
            {
                "area": area,
                "food_type": food_type,
                "time_of_day": time_of_day,
                "distance_km": distance_km,
                "items_in_order": items_in_order,
                "traffic_level": traffic_level,
                "weather": weather,
                "vehicle_type": vehicle_type,
            }
        ]
    )
    try:
        estimate = float(load_model().predict(order)[0])
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.error(f"Could not estimate delivery time: {exc}")
    else:
        st.success(f"Estimated delivery time: **{estimate:.0f} minutes**")
        st.caption("This is an estimate based on the order details provided.")
