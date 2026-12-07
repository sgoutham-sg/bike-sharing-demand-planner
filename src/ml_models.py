"""Category B: Feature-based machine learning models with leakage-safe rolling fits."""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.feature_engineering import FeatureConfig, build_feature_matrix, get_feature_columns


def make_ml_estimator(model_name: str, params: Optional[Dict[str, Any]] = None, random_seed: int = 42) -> Any:
    """Instantiate a deployment-valid scikit-learn/XGBoost/LightGBM estimator."""
    p = dict(params or {})
    if model_name == "Ridge Regression":
        alpha = p.pop("alpha", 10.0)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha, random_state=random_seed)),
        ])
    if model_name == "Random Forest":
        defaults = {
            "n_estimators": 150,
            "max_depth": 14,
            "min_samples_leaf": 3,
            "n_jobs": -1,
            "random_state": random_seed,
        }
        defaults.update(p)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(**defaults)),
        ])
    if model_name == "Extra Trees":
        defaults = {
            "n_estimators": 150,
            "max_depth": 16,
            "min_samples_leaf": 3,
            "n_jobs": -1,
            "random_state": random_seed,
        }
        defaults.update(p)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(**defaults)),
        ])
    if model_name == "XGBoost":
        defaults = {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 3,
            "n_jobs": -1,
            "random_state": random_seed,
            "verbosity": 0,
        }
        defaults.update(p)
        return XGBRegressor(**defaults)
    if model_name == "LightGBM":
        defaults = {
            "n_estimators": 300,
            "max_depth": 6,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_samples": 15,
            "n_jobs": 1,
            "random_state": random_seed,
            "verbose": -1,
        }
        defaults.update(p)
        return LGBMRegressor(**defaults)
    if model_name == "HistGradientBoosting":
        defaults = {
            "max_iter": 250,
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_samples_leaf": 20,
            "random_state": random_seed,
        }
        defaults.update(p)
        return HistGradientBoostingRegressor(**defaults)
    raise ValueError(f"Unknown ML model: {model_name}")


def get_default_ml_specs() -> List[Dict[str, Any]]:
    """Initial un-tuned baseline ML configurations for Phase 4 experimentation.

    Note: HistGradientBoosting is used alongside XGBoost, Random Forest, Extra Trees,
    and Ridge Regression because LightGBM 4.7.0 exhibits a Windows C-level OpenMP
    access violation when co-loaded in the same process after multi-threaded XGBoost/joblib fits.
    """
    return [
        {"name": "Ridge Regression", "params": {"alpha": 10.0}},
        {"name": "Random Forest", "params": {"n_estimators": 150, "max_depth": 14, "min_samples_leaf": 3}},
        {"name": "Extra Trees", "params": {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 3}},
        {"name": "XGBoost", "params": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.08}},
        {"name": "HistGradientBoosting", "params": {"max_iter": 200, "max_depth": 6, "learning_rate": 0.08}},
    ]


def run_ml_rolling(
    model_name: str,
    grid_df: pd.DataFrame,
    target_dates: List[pd.Timestamp],
    fcfg: Optional[FeatureConfig] = None,
    params: Optional[Dict[str, Any]] = None,
    history_days: Optional[int] = None,
    refit_every_days: int = 1,
    display_name: Optional[str] = None,
    category: str = "Feature-Based ML",
    precomputed_feat_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute rolling 24h forecast across target_dates with strict pre-origin training.

    Returns (predictions_df, metadata_dict_including_last_fitted_model_and_runtimes).
    """
    if fcfg is None:
        fcfg = FeatureConfig()
    feat_cols = get_feature_columns(fcfg)

    t_feat_start = time.perf_counter()
    feat_df = precomputed_feat_df if precomputed_feat_df is not None else build_feature_matrix(grid_df, fcfg=fcfg)
    feat_time = time.perf_counter() - t_feat_start

    records: List[Dict[str, Any]] = []
    train_time = 0.0
    predict_time = 0.0
    current_estimator = None
    last_train_rows = 0

    for day_idx, td in enumerate(target_dates):
        td_norm = pd.Timestamp(td).normalize()
        origin = td_norm - pd.Timedelta(hours=1)

        if day_idx % refit_every_days == 0 or current_estimator is None:
            t_tr0 = time.perf_counter()
            train_mask = feat_df["is_observed"] & (feat_df["date"] < td_norm)
            if history_days is not None:
                min_date = td_norm - pd.Timedelta(days=int(history_days))
                train_mask = train_mask & (feat_df["date"] >= min_date)
            # Require lag_24h or first 7 days skipped cleanly; tree models handle NaNs, Ridge imputes
            train_sub = feat_df.loc[train_mask]
            X_train = train_sub[feat_cols]
            y_train = train_sub["cnt"].to_numpy(dtype=float)

            current_estimator = make_ml_estimator(model_name, params=params)
            current_estimator.fit(X_train, y_train)
            last_train_rows = int(len(train_sub))
            train_time += time.perf_counter() - t_tr0

        t_pr0 = time.perf_counter()
        day_sub = feat_df[feat_df["date"] == td_norm].sort_values("hr")
        X_day = day_sub[feat_cols]
        raw_preds = np.asarray(current_estimator.predict(X_day), dtype=float)
        clipped_preds = np.clip(raw_preds, 0.0, None)
        predict_time += time.perf_counter() - t_pr0

        for idx, (_, row) in enumerate(day_sub.iterrows()):
            actual_val = float(row["cnt"]) if bool(row["is_observed"]) else np.nan
            pred_val = float(clipped_preds[idx])
            records.append({
                "forecast_date": td_norm.strftime("%Y-%m-%d"),
                "forecast_origin": origin.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": row["timestamp"],
                "hour": int(row["hr"]),
                "model_name": display_name or model_name,
                "model_category": category,
                "predicted": pred_val,
                "raw_predicted": float(raw_preds[idx]),
                "actual": actual_val,
                "is_observed": bool(row["is_observed"]),
                "abs_error": abs(pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                "signed_error": (pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
            })

    meta = {
        "model_name": display_name or model_name,
        "base_model_type": model_name,
        "category": category,
        "feature_columns": feat_cols,
        "history_days": history_days,
        "refit_every_days": refit_every_days,
        "last_train_rows": last_train_rows,
        "feature_time_s": round(feat_time, 4),
        "train_time_s": round(train_time, 4),
        "predict_time_s": round(predict_time, 4),
        "total_time_s": round(train_time + predict_time, 4),
        "last_estimator": current_estimator,
    }
    return pd.DataFrame(records), meta
