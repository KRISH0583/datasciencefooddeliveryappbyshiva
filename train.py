"""Train and evaluate a delivery-time regression model.

Run from this directory with: python train.py
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from model_components import FeatureEngineer, WeightedEnsemble


SEED = 42
TARGET = "delivery_time_min"
DATA_PATH = Path(__file__).with_name("dubai_food_delivery_time.csv")
MODEL_PATH = Path(__file__).with_name("delivery_time_model.joblib")
OUTPUT_DIR = Path(__file__).with_name("model_outputs")
MIN_VALID_TARGET = 0
MAX_VALID_TARGET = 240
N_SPLITS = 5
N_TRIALS = 50

LEAKAGE_PATTERN = re.compile(
    r"(^|_)(delivery_time|actual_delivery|delivered_at|arrival_time|"
    r"dropoff_time|completed_at|delivery_duration|elapsed_time)(_|$)",
    re.IGNORECASE,
)
ID_PATTERN = re.compile(r"(^|_)(id|uuid|identifier)$", re.IGNORECASE)
DATE_PATTERN = re.compile(
    r"(order|placed|created).*(date|time|at)|^(order_date|order_datetime|timestamp)$",
    re.IGNORECASE,
)


def identify_date_columns(frame: pd.DataFrame) -> list[str]:
    result = []
    for column in frame.columns:
        if DATE_PATTERN.search(str(column)):
            parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
            if parsed.notna().mean() >= 0.8:
                result.append(column)
    return result


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = []
    for column in frame.columns:
        name = str(column)
        if name == TARGET or ID_PATTERN.search(name) or LEAKAGE_PATTERN.search(name):
            excluded.append(column)
    return [column for column in frame.columns if column not in excluded]


def make_pipeline(model, date_columns: tuple[str, ...] = ()) -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_include=["object", "string", "category"])),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("features", FeatureEngineer(date_columns=date_columns)),
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def metrics(y_true, prediction) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "R2": float(r2_score(y_true, prediction)),
    }


def make_splits(X: pd.DataFrame, y: pd.Series, date_column: str | None):
    if date_column:
        ordered = pd.to_datetime(X[date_column], errors="coerce", utc=True)
        order = np.argsort(ordered.fillna(pd.Timestamp.min.tz_localize("UTC")).to_numpy())
        test_count = int(np.ceil(len(X) * 0.2))
        train_idx, test_idx = order[:-test_count], order[-test_count:]
        folds = list(TimeSeriesSplit(n_splits=N_SPLITS).split(np.arange(len(train_idx))))
        return train_idx, test_idx, folds, True

    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    train_groups = groups[train_idx]
    cv = GroupKFold(n_splits=N_SPLITS)
    folds = list(cv.split(X.iloc[train_idx], y.iloc[train_idx], train_groups))
    return train_idx, test_idx, folds, False


def valid_target_mask(y: pd.Series) -> np.ndarray:
    return y.gt(MIN_VALID_TARGET) & y.le(MAX_VALID_TARGET) & np.isfinite(y)


def model_factories():
    def options(defaults, params):
        return {**defaults, **(params or {})}

    return {
        "Ridge": lambda params=None: Ridge(**options({"alpha": 1.0}, params)),
        "Random Forest": lambda params=None: RandomForestRegressor(
            **options(
                {"n_estimators": 180, "min_samples_leaf": 2, "n_jobs": -1, "random_state": SEED},
                params,
            )
        ),
        "Extra Trees": lambda params=None: ExtraTreesRegressor(
            **options(
                {"n_estimators": 180, "min_samples_leaf": 2, "n_jobs": -1, "random_state": SEED},
                params,
            )
        ),
        "XGBoost": lambda params=None: XGBRegressor(
            **options(
                {
                    "n_estimators": 220,
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "subsample": 0.85,
                    "colsample_bytree": 0.85,
                    "objective": "reg:squarederror",
                    "tree_method": "hist",
                    "n_jobs": 4,
                    "random_state": SEED,
                    "verbosity": 0,
                },
                params,
            )
        ),
        "LightGBM": lambda params=None: LGBMRegressor(
            **options(
                {"n_estimators": 220, "learning_rate": 0.05, "verbosity": -1, "n_jobs": 4, "random_state": SEED},
                params,
            )
        ),
        "CatBoost": lambda params=None: CatBoostRegressor(
            **options(
                {
                    "iterations": 220,
                    "learning_rate": 0.05,
                    "depth": 6,
                    "loss_function": "RMSE",
                    "verbose": False,
                    "allow_writing_files": False,
                    "thread_count": 4,
                    "random_seed": SEED,
                },
                params,
            )
        ),
    }


def cv_evaluate(name: str, factory, X, y, folds, date_columns=()) -> tuple[dict, list[float]]:
    scores = []
    for train_idx, valid_idx in folds:
        train_mask = valid_target_mask(y.iloc[train_idx]).to_numpy()
        fit_idx = train_idx[train_mask]
        if len(fit_idx) == 0:
            raise ValueError(f"No valid training targets in a CV fold for {name}.")
        estimator = factory() if name == "Weighted ensemble" else make_pipeline(factory(), date_columns=date_columns)
        estimator.fit(X.iloc[fit_idx], y.iloc[fit_idx])
        prediction = estimator.predict(X.iloc[valid_idx])
        valid_mask = valid_target_mask(y.iloc[valid_idx]).to_numpy()
        scores.append(metrics(y.iloc[valid_idx].iloc[valid_mask], prediction[valid_mask]))
    aggregate = {
        key: float(np.mean([score[key] for score in scores]))
        for key in ["RMSE", "MAE", "R2"]
    }
    return aggregate, [score["RMSE"] for score in scores]


def tuned_parameters(name: str, trial: optuna.Trial) -> dict:
    if name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if name in ("Random Forest", "Extra Trees"):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 180, 500, step=40),
            "max_depth": trial.suggest_int("max_depth", 5, 24),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_float("max_features", 0.55, 1.0),
        }
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 180, 500, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 180, 500, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "num_leaves": trial.suggest_int("num_leaves", 8, 48),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
        }
    if name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 180, 500, step=40),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
    raise ValueError(f"No tuning search space defined for {name}.")


def tune_model(name: str, factory, X, y, folds, date_columns=()) -> tuple[dict, dict]:
    def objective(trial):
        params = tuned_parameters(name, trial)
        scores = []
        for train_idx, valid_idx in folds:
            fit_mask = valid_target_mask(y.iloc[train_idx]).to_numpy()
            fit_idx = train_idx[fit_mask]
            estimator = make_pipeline(factory(params), date_columns=date_columns)
            estimator.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            prediction = estimator.predict(X.iloc[valid_idx])
            valid_mask = valid_target_mask(y.iloc[valid_idx]).to_numpy()
            scores.append(
                metrics(y.iloc[valid_idx].iloc[valid_mask], prediction[valid_mask])["RMSE"]
            )
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        study_name=f"dubai_delivery_{name.lower().replace(' ', '_')}",
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    return study.best_params, {"best_cv_rmse": study.best_value, "trials": len(study.trials)}


def audit_dataset(frame: pd.DataFrame, date_columns: list[str], features: list[str]) -> dict:
    print(f"Shape: {frame.shape}")
    print("\nColumns and dtypes:")
    print(frame.dtypes.to_string())
    print("\nMissing values:")
    print(frame.isna().sum().to_string())
    print(f"\nExact duplicate rows: {frame.duplicated().sum()}")
    print(f"\nTarget distribution ({TARGET}):")
    print(frame[TARGET].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_string())
    bad_y = ~valid_target_mask(frame[TARGET])
    print(f"Impossible target values (<=0 or >{MAX_VALID_TARGET}): {int(bad_y.sum())}")
    print(f"Feature columns retained: {features}")
    print(f"Excluded identifier/leakage columns: {sorted(set(frame.columns) - set(features) - {TARGET})}")
    print(f"Detected order-date columns: {date_columns or 'none'}")
    return {
        "shape": list(frame.shape),
        "columns": list(frame.columns),
        "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
        "exact_duplicates": int(frame.duplicated().sum()),
        "impossible_targets": int(bad_y.sum()),
        "valid_targets": int((~bad_y).sum()),
        "target_summary": frame[TARGET].describe().to_dict(),
        "excluded_columns": sorted(set(frame.columns) - set(features) - {TARGET}),
        "date_columns": date_columns,
    }


def save_shap_plot(model_for_explanation, X_explain: pd.DataFrame, output_path: Path):
    pipeline = model_for_explanation
    transformed = pipeline[:-1].transform(X_explain)
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    if isinstance(pipeline.named_steps["model"], Ridge):
        explainer = shap.LinearExplainer(pipeline.named_steps["model"], transformed)
        values = explainer.shap_values(transformed)
    else:
        explainer = shap.TreeExplainer(pipeline.named_steps["model"])
        values = explainer.shap_values(transformed)
    values = np.asarray(values)
    importance = np.abs(values).mean(axis=0)
    top = np.argsort(importance)[-20:]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(np.asarray(names)[top], importance[top], color="#168aad")
    ax.set_title("Mean absolute SHAP value (top 20)")
    ax.set_xlabel("Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-tuning",
        type=Path,
        help="Reuse completed Optuna results from a JSON file instead of rerunning 50 trials per model.",
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OUTPUT_DIR.mkdir(exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH)
    if TARGET not in frame.columns:
        raise ValueError(f"Expected target column {TARGET!r}; found: {frame.columns.tolist()}")
    if frame[TARGET].isna().any():
        raise ValueError(f"The target {TARGET!r} contains missing values; investigate before training.")

    dates = identify_date_columns(frame)
    features = feature_columns(frame)
    audit = audit_dataset(frame, dates, features)
    X_all = frame[features].copy()
    y_all = pd.to_numeric(frame[TARGET], errors="raise")
    date_column = dates[0] if dates else None
    train_idx, test_idx, folds, chronological = make_splits(X_all, y_all, date_column)
    X_train, y_train = X_all.iloc[train_idx].reset_index(drop=True), y_all.iloc[train_idx].reset_index(drop=True)
    X_test, y_test = X_all.iloc[test_idx].reset_index(drop=True), y_all.iloc[test_idx].reset_index(drop=True)
    folds = [(a, b) for a, b in folds]
    audit["split"] = {
        "strategy": "latest 20% by order date" if chronological else "seeded 80/20 group holdout",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_fraction": len(X_test) / len(frame),
        "cv": "TimeSeriesSplit" if chronological else "GroupKFold",
        "folds": N_SPLITS,
    }
    (OUTPUT_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    print(f"\nSplit: {audit['split']}")
    print(
        "Training labels used for fitting: "
        f"{int(valid_target_mask(y_train).sum())}/{len(y_train)} "
        "(CV optimization scores only physically valid validation labels; all test rows are evaluated)."
    )

    factories = model_factories()
    cv_rows = []
    baseline_scores = []
    for train_fold, valid_fold in folds:
        baseline = float(y_train.iloc[train_fold][valid_target_mask(y_train.iloc[train_fold])].mean())
        valid_mask = valid_target_mask(y_train.iloc[valid_fold]).to_numpy()
        baseline_scores.append(
            metrics(
                y_train.iloc[valid_fold].iloc[valid_mask],
                np.full(int(valid_mask.sum()), baseline),
            )
        )
    baseline_metrics = {
        key: float(np.mean([score[key] for score in baseline_scores]))
        for key in ["RMSE", "MAE", "R2"]
    }
    cv_rows.append({"Model": "Mean baseline", **baseline_metrics, "Status": "default"})

    default_results = {}
    for name, factory in factories.items():
        print(f"\nCross-validating {name}...")
        score, _ = cv_evaluate(name, factory, X_train, y_train, folds, tuple(dates))
        default_results[name] = score
        cv_rows.append({"Model": name, **score, "Status": "default"})
        print(f"  CV RMSE={score['RMSE']:.3f}, MAE={score['MAE']:.3f}, R2={score['R2']:.4f}")

    top_three = sorted(factories, key=lambda model_name: default_results[model_name]["RMSE"])[:3]
    print(f"\nTuning top three default candidates (50 Optuna trials each): {top_three}")
    cached_tuning = None
    if args.reuse_tuning:
        cached_tuning = json.loads(args.reuse_tuning.read_text(encoding="utf-8"))
    tuned_factories = {}
    tuned_results = {}
    tuning_summary = {}
    for name in top_three:
        if cached_tuning is None:
            params, summary = tune_model(name, factories[name], X_train, y_train, folds, tuple(dates))
        else:
            if name not in cached_tuning:
                raise ValueError(f"Tuning cache {args.reuse_tuning} has no result for {name}.")
            params = cached_tuning[name]["best_params"]
            summary = {
                "best_cv_rmse": cached_tuning[name]["best_cv_rmse"],
                "trials": cached_tuning[name]["trials"],
                "reused": True,
            }
        factory = lambda params=params, base=factories[name]: base(params)
        score, _ = cv_evaluate(name, factory, X_train, y_train, folds, tuple(dates))
        tuned_factories[name] = factory
        tuned_results[name] = score
        tuning_summary[name] = {"best_params": params, **summary}
        cv_rows.append({"Model": f"{name} (tuned)", **score, "Status": "tuned"})
        print(f"  {name}: tuned CV RMSE={score['RMSE']:.3f}; params={params}")

    eligible = dict(factories)
    eligible.update({f"{name} (tuned)": tuned_factories[name] for name in tuned_factories})
    eligible_scores = dict(default_results)
    eligible_scores.update({f"{name} (tuned)": tuned_results[name] for name in tuned_results})
    best_names = sorted(eligible_scores, key=lambda model_name: eligible_scores[model_name]["RMSE"])[:3]
    best_factories = [eligible[name] for name in best_names]
    weights = [1 / max(eligible_scores[name]["RMSE"], 1e-6) for name in best_names]
    ensemble_factory = lambda: WeightedEnsemble(
        estimators=[make_pipeline(factory(), date_columns=tuple(dates)) for factory in best_factories],
        weights=weights,
    )
    ensemble_score, _ = cv_evaluate(
        "Weighted ensemble", ensemble_factory, X_train, y_train, folds, tuple(dates)
    )
    cv_rows.append({"Model": "Weighted ensemble", **ensemble_score, "Status": "CV check"})
    eligible_scores["Weighted ensemble"] = ensemble_score
    eligible["Weighted ensemble"] = ensemble_factory
    print(f"\nWeighted ensemble CV RMSE={ensemble_score['RMSE']:.3f}")

    cv_table = pd.DataFrame(cv_rows).sort_values("RMSE").reset_index(drop=True)
    cv_table.to_csv(OUTPUT_DIR / "cv_model_metrics.csv", index=False)
    final_name = min(eligible_scores, key=lambda model_name: eligible_scores[model_name]["RMSE"])
    final_estimator = (
        eligible[final_name]()
        if final_name == "Weighted ensemble"
        else make_pipeline(eligible[final_name](), date_columns=tuple(dates))
    )
    fit_mask = valid_target_mask(y_train).to_numpy()
    final_estimator.fit(X_train.loc[fit_mask], y_train.loc[fit_mask])

    # The test set is touched only here, after CV model/ensemble selection is complete.
    test_prediction = final_estimator.predict(X_test)
    test_metrics = metrics(y_test, test_prediction)
    pd.DataFrame(
        {"actual": y_test, "predicted": test_prediction, "residual": y_test - test_prediction}
    ).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    largest = frame.iloc[test_idx].reset_index(drop=True).copy()
    largest["predicted_delivery_time_min"] = test_prediction
    largest["absolute_error_min"] = np.abs(y_test.to_numpy() - test_prediction)
    largest.nlargest(20, "absolute_error_min").to_csv(OUTPUT_DIR / "largest_test_errors.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, test_prediction, alpha=0.45, s=18)
    low, high = min(y_test.min(), test_prediction.min()), max(y_test.max(), test_prediction.max())
    ax.plot([low, high], [low, high], linestyle="--", color="black")
    ax.set(xlabel="Actual delivery time (min)", ylabel="Predicted delivery time (min)", title=f"Test actual vs predicted: {final_name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    residuals = y_test.to_numpy() - test_prediction
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(test_prediction, residuals, alpha=0.45, s=18)
    ax.axhline(0, color="black", linestyle="--")
    ax.set(xlabel="Predicted delivery time (min)", ylabel="Residual (actual - predicted)", title="Test residuals")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residuals.png", dpi=160)
    plt.close(fig)

    explain_model = final_estimator
    if final_name == "Weighted ensemble":
        best_base_name = min(best_names, key=lambda model_name: eligible_scores[model_name]["RMSE"])
        explain_model = make_pipeline(eligible[best_base_name](), date_columns=tuple(dates))
        explain_model.fit(X_train.loc[fit_mask], y_train.loc[fit_mask])
        audit["shap_note"] = f"SHAP shown for the best ensemble base model: {best_base_name}."
    try:
        save_shap_plot(explain_model, X_test.iloc[: min(500, len(X_test))], OUTPUT_DIR / "shap_feature_importance.png")
    except Exception as exc:
        audit["shap_error"] = f"{type(exc).__name__}: {exc}"
        print(f"SHAP plot could not be generated: {audit['shap_error']}")

    joblib.dump(final_estimator, MODEL_PATH)
    results = {
        "seed": SEED,
        "target": TARGET,
        "selected_model": final_name,
        "cv_metrics": eligible_scores[final_name],
        "test_metrics": test_metrics,
        "test_rows_scored": len(X_test),
        "test_rows_with_impossible_targets": int((~valid_target_mask(y_test)).sum()),
        "training_rows_excluded_for_impossible_target": int((~valid_target_mask(y_train)).sum()),
        "tuning": tuning_summary,
        "ensemble_cv_metrics": ensemble_score,
    }
    (OUTPUT_DIR / "training_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    (OUTPUT_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    print("\nCV model comparison (lower RMSE/MAE is better):")
    print(cv_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected using CV only: {final_name}")
    print(f"One-time held-out test metrics on all {len(y_test)} rows: {test_metrics}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
