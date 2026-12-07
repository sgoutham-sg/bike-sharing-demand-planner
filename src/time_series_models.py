"""Category C: Classical time-series forecasting models (ETS, SARIMA, SARIMAX).

All classical models consume strictly pre-origin hourly series (date < target_date)
and produce 24-hour-ahead multi-step forecasts from the daily origin. Missing
historical slots inside the pre-origin buffer are filled using same-hour
backward/forward historical lookup (never touching the forecast target day) so
state-space models receive a contiguous regular hourly series.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

EXOG_CALENDAR_COLS = [
    "workingday",
    "holiday",
    "hr_sin",
    "hr_cos",
    "is_morning_rush",
    "is_evening_rush",
    "is_weekend_midday",
]


def _prepare_contiguous_history(history_df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Prepare contiguous hourly history strictly before target date without target leakage."""
    end_ts = history_df["timestamp"].max()
    start_ts = end_ts - pd.Timedelta(days=window_days) + pd.Timedelta(hours=1)
    sub = history_df[history_df["timestamp"] >= start_ts].sort_values("timestamp").copy()

    # Fill missing historical slots using same-hour mean/interpolation strictly within history
    if sub["cnt"].isna().any():
        sub["cnt"] = sub.groupby("hr")["cnt"].transform(lambda s: s.ffill().bfill())
        if sub["cnt"].isna().any():
            sub["cnt"] = sub["cnt"].fillna(sub["cnt"].median())

    # Ensure deterministic calendar exogenous columns exist
    sub["hr_sin"] = np.sin(2.0 * np.pi * sub["hr"] / 24.0)
    sub["hr_cos"] = np.cos(2.0 * np.pi * sub["hr"] / 24.0)
    sub["is_morning_rush"] = ((sub["workingday"] == 1) & (sub["hr"].isin([7, 8, 9]))).astype(float)
    sub["is_evening_rush"] = ((sub["workingday"] == 1) & (sub["hr"].isin([17, 18, 19]))).astype(float)
    sub["is_weekend_midday"] = ((sub["workingday"] == 0) & (sub["hr"].between(10, 17))).astype(float)
    return sub


def _prepare_future_exog(target_day_df: pd.DataFrame) -> pd.DataFrame:
    fut = target_day_df.sort_values("hr").copy()
    fut["hr_sin"] = np.sin(2.0 * np.pi * fut["hr"] / 24.0)
    fut["hr_cos"] = np.cos(2.0 * np.pi * fut["hr"] / 24.0)
    fut["is_morning_rush"] = ((fut["workingday"] == 1) & (fut["hr"].isin([7, 8, 9]))).astype(float)
    fut["is_evening_rush"] = ((fut["workingday"] == 1) & (fut["hr"].isin([17, 18, 19]))).astype(float)
    fut["is_weekend_midday"] = ((fut["workingday"] == 0) & (fut["hr"].between(10, 17))).astype(float)
    return fut[EXOG_CALENDAR_COLS]


def run_ets_rolling(
    grid_df: pd.DataFrame,
    target_dates: List[pd.Timestamp],
    window_days: int = 56,
    seasonal_periods: int = 168,
    model_name: str = "ETS (Holt-Winters 168h)",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rolling 24h Holt-Winters Exponential Smoothing with weekly (168h) seasonality."""
    records: List[Dict[str, Any]] = []
    train_time = 0.0
    predict_time = 0.0
    last_components: Optional[Dict[str, Any]] = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for td in target_dates:
            td_norm = pd.Timestamp(td).normalize()
            origin = td_norm - pd.Timedelta(hours=1)
            history_df = grid_df[grid_df["date"] < td_norm]
            target_day_df = grid_df[grid_df["date"] == td_norm].sort_values("hr")

            hist_sub = _prepare_contiguous_history(history_df, window_days=window_days)
            y_hist = hist_sub["cnt"].to_numpy(dtype=float)

            t0 = time.perf_counter()
            model = ExponentialSmoothing(
                y_hist,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=seasonal_periods,
                initialization_method="heuristic",
            )
            fit_res = model.fit(optimized=True, use_brute=False)
            train_time += time.perf_counter() - t0

            t1 = time.perf_counter()
            raw_fcst = np.asarray(fit_res.forecast(24), dtype=float)
            preds = np.clip(raw_fcst, 0.0, None)
            predict_time += time.perf_counter() - t1

            last_components = {
                "level": float(fit_res.level[-1]),
                "trend": float(fit_res.trend[-1]) if fit_res.trend is not None else 0.0,
                "seasonal_last_24": [float(x) for x in fit_res.season[-seasonal_periods:-seasonal_periods + 24]],
                "alpha": float(fit_res.params.get("smoothing_level", np.nan)),
                "beta": float(fit_res.params.get("smoothing_trend", np.nan)),
                "gamma": float(fit_res.params.get("smoothing_seasonal", np.nan)),
            }

            for idx, (_, row) in enumerate(target_day_df.iterrows()):
                actual_val = float(row["cnt"]) if bool(row["is_observed"]) else np.nan
                pred_val = float(preds[idx])
                records.append({
                    "forecast_date": td_norm.strftime("%Y-%m-%d"),
                    "forecast_origin": origin.strftime("%Y-%m-%d %H:%M:%S"),
                    "timestamp": row["timestamp"],
                    "hour": int(row["hr"]),
                    "model_name": model_name,
                    "model_category": "Classical Time-Series",
                    "predicted": pred_val,
                    "actual": actual_val,
                    "is_observed": bool(row["is_observed"]),
                    "abs_error": abs(pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                    "signed_error": (pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                    "ts_components": {
                        "level": round(last_components["level"], 2),
                        "trend": round(last_components["trend"], 3),
                        "seasonal": round(last_components["seasonal_last_24"][idx], 2),
                    },
                })

    meta = {
        "model_name": model_name,
        "category": "Classical Time-Series",
        "window_days": window_days,
        "seasonal_periods": seasonal_periods,
        "train_time_s": round(train_time, 4),
        "predict_time_s": round(predict_time, 4),
        "total_time_s": round(train_time + predict_time, 4),
        "last_components": last_components,
    }
    return pd.DataFrame(records), meta


def run_sarima_rolling(
    grid_df: pd.DataFrame,
    target_dates: List[pd.Timestamp],
    window_days: int = 28,
    order: Tuple[int, int, int] = (1, 0, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 0, 24),
    use_calendar_exog: bool = False,
    refit_every_days: int = 7,
    model_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rolling 24h SARIMA or SARIMAX (with known-in-advance calendar exog).

    Refits parameters every `refit_every_days` days and applies fitted state-space
    parameters via `.apply()` on intermediate days so 28-day rolling evaluation
    remains fast on CPU while strictly respecting daily forecast origins.
    """
    if model_name is None:
        model_name = "SARIMAX (Calendar Exog)" if use_calendar_exog else "SARIMA (24h Seasonal)"

    records: List[Dict[str, Any]] = []
    train_time = 0.0
    predict_time = 0.0
    fitted_params = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for day_idx, td in enumerate(target_dates):
            td_norm = pd.Timestamp(td).normalize()
            origin = td_norm - pd.Timedelta(hours=1)
            history_df = grid_df[grid_df["date"] < td_norm]
            target_day_df = grid_df[grid_df["date"] == td_norm].sort_values("hr")

            hist_sub = _prepare_contiguous_history(history_df, window_days=window_days)
            y_hist = hist_sub["cnt"].to_numpy(dtype=float)
            exog_hist = hist_sub[EXOG_CALENDAR_COLS].to_numpy(dtype=float) if use_calendar_exog else None
            exog_fut = _prepare_future_exog(target_day_df).to_numpy(dtype=float) if use_calendar_exog else None

            t0 = time.perf_counter()
            mod = SARIMAX(
                y_hist,
                exog=exog_hist,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            if day_idx % refit_every_days == 0 or fitted_params is None:
                res = mod.fit(disp=False, maxiter=40)
                fitted_params = res.params
            else:
                res = mod.smooth(fitted_params)
            train_time += time.perf_counter() - t0

            t1 = time.perf_counter()
            fcst = res.get_forecast(steps=24, exog=exog_fut)
            raw_preds = np.asarray(fcst.predicted_mean, dtype=float)
            preds = np.clip(raw_preds, 0.0, None)
            predict_time += time.perf_counter() - t1

            exog_effect = np.zeros(24, dtype=float)
            if use_calendar_exog:
                # Extract exogenous beta * exog_fut contribution relative to history mean
                exog_names = [n for n in res.param_names if n.startswith("x")]
                if len(exog_names) == len(EXOG_CALENDAR_COLS):
                    betas = np.array([res.params[i] for i, n in enumerate(res.param_names) if n.startswith("x")], dtype=float)
                    exog_mean = exog_hist.mean(axis=0)
                    exog_effect = (exog_fut - exog_mean) @ betas

            for idx, (_, row) in enumerate(target_day_df.iterrows()):
                actual_val = float(row["cnt"]) if bool(row["is_observed"]) else np.nan
                pred_val = float(preds[idx])
                records.append({
                    "forecast_date": td_norm.strftime("%Y-%m-%d"),
                    "forecast_origin": origin.strftime("%Y-%m-%d %H:%M:%S"),
                    "timestamp": row["timestamp"],
                    "hour": int(row["hr"]),
                    "model_name": model_name,
                    "model_category": "Classical Time-Series",
                    "predicted": pred_val,
                    "actual": actual_val,
                    "is_observed": bool(row["is_observed"]),
                    "abs_error": abs(pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                    "signed_error": (pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                    "ts_components": {
                        "calendar_exog_effect": round(float(exog_effect[idx]), 2),
                        "ar_seasonal_base": round(float(pred_val - exog_effect[idx]), 2),
                    },
                })

    meta = {
        "model_name": model_name,
        "category": "Classical Time-Series",
        "window_days": window_days,
        "order": str(order),
        "seasonal_order": str(seasonal_order),
        "use_calendar_exog": use_calendar_exog,
        "refit_every_days": refit_every_days,
        "train_time_s": round(train_time, 4),
        "predict_time_s": round(predict_time, 4),
        "total_time_s": round(train_time + predict_time, 4),
    }
    return pd.DataFrame(records), meta
