"""Reusable custom estimators used by training and the saved model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Normalize known categories and build safe, order-time features."""

    def __init__(self, date_columns: tuple[str, ...] = ()):
        self.date_columns = date_columns

    @staticmethod
    def _canonicalize(series: pd.Series, aliases: dict[str, str]) -> pd.Series:
        normalized = series.astype("string").str.strip().str.lower()
        return normalized.map(aliases).fillna(normalized).astype("object")

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        self.input_columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.reindex(columns=self.input_columns_).copy()
        aliases = {
            "area": {
                "dubai marina": "Dubai Marina",
                "jvc": "Jumeirah Village Circle",
                "jumeirah village circle": "Jumeirah Village Circle",
                "downtown": "Downtown Dubai",
                "downtown dubai": "Downtown Dubai",
            },
            "food_type": {"burger": "Burgers"},
            "traffic_level": {
                "med": "Medium",
                "medium": "Medium",
                "high": "High",
                "low": "Low",
            },
            "vehicle_type": {
                "motorcycle": "Motorbike",
                "motorbike": "Motorbike",
                "bike": "Bicycle",
                "bicycle": "Bicycle",
            },
            "weather": {
                "clear": "Clear",
                "extreme heat": "Extreme heat",
                "sandstorm": "Sandstorm",
                "rain": "Rain",
                "fog": "Fog",
            },
            "time_of_day": {
                "late night": "Late night",
                "morning": "Morning",
                "lunch": "Lunch",
                "afternoon": "Afternoon",
                "evening": "Evening",
            },
        }
        for column, mapping in aliases.items():
            if column in frame.columns:
                frame[column] = self._canonicalize(frame[column], mapping)

        if "distance_km" in frame.columns:
            distance = pd.to_numeric(frame["distance_km"], errors="coerce")
            frame["distance_km"] = distance.where(distance.between(0.1, 100))
        if "items_in_order" in frame.columns:
            items = pd.to_numeric(frame["items_in_order"], errors="coerce")
            frame["items_in_order"] = items.where(items.between(1, 100))

        if "time_of_day" in frame.columns:
            hour_proxy = frame["time_of_day"].map(
                {"Morning": 9, "Lunch": 13, "Afternoon": 16, "Evening": 19, "Late night": 23}
            )
            frame["hour_proxy"] = hour_proxy
            frame["rush_hour_proxy"] = hour_proxy.isin([9, 13, 19]).astype(float)

        for column in self.date_columns:
            if column in frame.columns:
                timestamp = pd.to_datetime(frame[column], errors="coerce", utc=True)
                frame["order_hour"] = timestamp.dt.hour
                frame["day_of_week"] = timestamp.dt.dayofweek
                frame["is_weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype(float)
                frame["rush_hour"] = timestamp.dt.hour.isin([7, 8, 9, 12, 13, 14, 17, 18, 19]).astype(float)
                frame = frame.drop(columns=[column])

        if "distance_km" in frame.columns:
            distance = pd.to_numeric(frame["distance_km"], errors="coerce")
            if "traffic_level" in frame.columns:
                traffic_score = frame["traffic_level"].map({"Low": 0.0, "Medium": 1.0, "High": 2.0})
                frame["distance_x_traffic"] = distance * traffic_score
            if "weather" in frame.columns:
                weather_factor = frame["weather"].map(
                    {"Clear": 1.0, "Fog": 1.1, "Extreme heat": 1.15, "Rain": 1.25, "Sandstorm": 1.4}
                )
                frame["distance_x_weather"] = distance * weather_factor

        for column in frame.select_dtypes(include=["object", "string"]).columns:
            frame[column] = frame[column].replace(r"^\s*$", np.nan, regex=True)
        return frame


class WeightedEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        self.estimators_ = [clone(estimator).fit(X, y) for estimator in self.estimators]
        weight_array = np.asarray(self.weights, dtype=float)
        self.weights_ = weight_array / weight_array.sum()
        return self

    def predict(self, X):
        predictions = np.asarray([estimator.predict(X) for estimator in self.estimators_])
        return np.average(predictions, axis=0, weights=self.weights_)
