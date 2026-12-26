# Dubai food delivery time model

Install dependencies and train:

```powershell
python -m pip install -r requirements.txt
python train.py
```

For local retraining, place `dubai_food_delivery_time.csv` alongside `train.py`; the dataset is intentionally not committed.

Run the Streamlit app locally after the saved model is available. Clients enter order details in the form and receive an individual estimate; no CSV upload is required:

```powershell
streamlit run app.py
```

For Streamlit Community Cloud, select `app.py` as the entry point and include `model_components.py`, `delivery_time_model.joblib`, `requirements.txt`, and `app.py` in the repository. Do not commit `.env` or the training CSV.

Predict from a CSV of order-time features using the command line:

```powershell
python predict.py new_orders.csv --output predictions.csv
```

The target is `delivery_time_min`. `order_id` and delivery-outcome-derived fields are excluded. With no order date available, training uses a fixed-seed 80/20 holdout and 5-fold grouped cross-validation to keep identical feature rows together. Preprocessing is fitted within each CV fold. Invalid target labels (non-positive or over 240 minutes) are excluded from model fitting and CV optimization scores. Every held-out test row, including those labels, is retained in the final RMSE/MAE/R² evaluation. Test evaluation is performed once after CV model selection.

Training saves `delivery_time_model.joblib` and audit, CV, test-prediction, error, and plot outputs in `model_outputs/`. The timing proxies derived from `time_of_day` are not real order timestamps; weekday/weekend cannot be derived because no date is present.

## Measured result

The CV-selected model was tuned CatBoost: valid-label 5-fold CV RMSE **6.73 min** (MAE 4.76, R² 0.671). On the untouched 2,004-row test set, scored with every row included, RMSE was **87.99 min** (MAE 8.68, R² 0.007). Ten test targets were impossible (negative or over 240 min), including values up to 2,400 min; these dominate squared error. The largest-error rows are in `model_outputs/largest_test_errors.csv`.

The main data improvements are fixing duration units/invalid labels and adding placed, prepared, picked-up, and delivered timestamps, plus actual route distance and time-aligned traffic/weather. See `model_outputs/cv_model_metrics.csv` for every candidate’s CV metrics and the PNGs for test diagnostics and SHAP feature importance.
