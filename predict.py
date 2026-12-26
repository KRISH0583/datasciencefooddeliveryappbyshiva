"""Generate delivery-time predictions from a CSV using the saved training pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="CSV containing order-time input features")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).with_name("delivery_time_model.joblib"),
        help="Path to the saved model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.csv"),
        help="Output CSV path (default: predictions.csv)",
    )
    args = parser.parse_args()
    if not args.input_csv.exists():
        parser.error(f"Input CSV does not exist: {args.input_csv}")
    if not args.model.exists():
        parser.error(f"Saved model does not exist: {args.model}. Run train.py first.")
    model = joblib.load(args.model)
    orders = pd.read_csv(args.input_csv)
    predictions = model.predict(orders)
    result = orders.copy()
    result["predicted_delivery_time_min"] = predictions
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
