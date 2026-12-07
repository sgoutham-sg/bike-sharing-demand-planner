"""Evaluation metrics at hourly and daily aggregation levels."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error as percentage (0-100+)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return float("nan")
    return float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom)


def compute_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error: mean(predicted - actual). Positive = overprediction."""
    return float(np.mean(y_pred - y_true))


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE (%) safely handling 0 actuals and 0 predictions."""
    denom = np.abs(y_true) + np.abs(y_pred)
    num = 2.0 * np.abs(y_pred - y_true)
    ratio = np.where(denom == 0.0, 0.0, num / np.where(denom == 0.0, 1.0, denom))
    return float(100.0 * np.mean(ratio))


def compute_metrics_array(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute full suite of regression metrics on finite aligned arrays."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[valid]
    yp = y_pred[valid]
    if len(yt) == 0:
        return {
            "n_valid": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "wape_pct": float("nan"),
            "bias": float("nan"),
            "r2": float("nan"),
            "smape_pct": float("nan"),
        }
    return {
        "n_valid": int(len(yt)),
        "mae": round(compute_mae(yt, yp), 4),
        "rmse": round(compute_rmse(yt, yp), 4),
        "wape_pct": round(compute_wape(yt, yp), 4),
        "bias": round(compute_bias(yt, yp), 4),
        "r2": round(float(r2_score(yt, yp)) if len(yt) >= 2 else float("nan"), 4),
        "smape_pct": round(compute_smape(yt, yp), 4),
    }


def evaluate_predictions(pred_df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate predictions at both hourly and daily aggregated levels.

    Expects columns: forecast_date, hour, predicted, actual, is_observed.
    Missing actuals (`is_observed == False` or `actual.isna()`) are strictly
    excluded from both hourly metrics and matched daily totals.
    """
    df = pred_df.copy()
    valid_mask = df["is_observed"].astype(bool) & df["actual"].notna() & df["predicted"].notna()
    valid_df = df.loc[valid_mask]

    hourly_metrics = compute_metrics_array(
        valid_df["actual"].to_numpy(),
        valid_df["predicted"].to_numpy(),
    )
    hourly_metrics["n_total_slots"] = int(len(df))
    hourly_metrics["n_missing_slots"] = int(len(df) - len(valid_df))

    # Daily aggregation over matched observed hours only (apples-to-apples)
    daily_obs = (
        valid_df.groupby("forecast_date", as_index=False)
        .agg(
            actual_observed_sum=("actual", "sum"),
            predicted_matched_sum=("predicted", "sum"),
            observed_hours=("actual", "count"),
        )
    )
    daily_all = (
        df.groupby("forecast_date", as_index=False)
        .agg(predicted_full_24h_sum=("predicted", "sum"), total_slots=("hour", "count"))
    )
    daily_merged = daily_all.merge(daily_obs, on="forecast_date", how="left")
    incomplete_days: List[Dict[str, Any]] = []
    for _, r in daily_merged[daily_merged["observed_hours"] < 24].iterrows():
        incomplete_days.append(
            {
                "date": str(r["forecast_date"]),
                "observed_hours": int(r["observed_hours"]),
                "missing_hours": int(24 - r["observed_hours"]),
            }
        )

    daily_metrics = compute_metrics_array(
        daily_merged["actual_observed_sum"].to_numpy(),
        daily_merged["predicted_matched_sum"].to_numpy(),
    )
    daily_metrics["n_days_total"] = int(len(daily_merged))
    daily_metrics["n_days_complete_24h"] = int((daily_merged["observed_hours"] == 24).sum())
    daily_metrics["incomplete_dates"] = incomplete_days

    # Interval coverage if bounds present
    interval_stats: Dict[str, Any] = {}
    if "pi_lower" in df.columns and "pi_upper" in df.columns:
        pi_valid = valid_df[valid_df["pi_lower"].notna() & valid_df["pi_upper"].notna()]
        if len(pi_valid) > 0:
            inside = (pi_valid["actual"] >= pi_valid["pi_lower"]) & (
                pi_valid["actual"] <= pi_valid["pi_upper"]
            )
            interval_stats = {
                "n_pi_evaluated": int(len(pi_valid)),
                "empirical_coverage_pct": round(100.0 * float(inside.mean()), 2),
                "mean_interval_width": round(
                    float((pi_valid["pi_upper"] - pi_valid["pi_lower"]).mean()), 2
                ),
            }

    return {
        "hourly": hourly_metrics,
        "daily": daily_metrics,
        "prediction_intervals": interval_stats,
    }
