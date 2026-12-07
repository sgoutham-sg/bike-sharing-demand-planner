"""Category A: Simple baseline forecasting models.

All baselines strictly use observations prior to the target forecast date D
(forecast origin = D - 1 day, 23:00:00), preserve missing timestamps as NaN
without zero-imputation, and implement documented fallbacks when a historical
lag slot is missing.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


class BaseBaselineModel:
    """Base interface for rolling 24-hour-ahead baseline models."""

    name: str = "BaseBaseline"
    category: str = "Baseline"

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Return 24 hourly predictions and per-hour mathematical trace dicts."""
        raise NotImplementedError


def _lookup_same_hour_prior(
    history_df: pd.DataFrame,
    target_ts: pd.Timestamp,
    days_back_candidates: List[int],
) -> Tuple[float | None, int | None, pd.Timestamp | None]:
    """Find first observed same-hour cnt among candidate day offsets."""
    obs = history_df[history_df["is_observed"]].set_index("timestamp")["cnt"]
    for d_back in days_back_candidates:
        cand_ts = target_ts - pd.Timedelta(days=d_back)
        if cand_ts in obs.index and pd.notna(obs.loc[cand_ts]):
            return float(obs.loc[cand_ts]), d_back, cand_ts
    return None, None, None


class PersistenceBaseline(BaseBaselineModel):
    """Most recent available observed rental count for the same hour prior to origin."""

    name = "Persistence Baseline"

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        obs_df = history_df[history_df["is_observed"]]
        obs_series = obs_df.set_index("timestamp")["cnt"]
        global_mean = float(obs_df["cnt"].mean())

        preds = []
        traces = []
        for _, row in target_day_df.sort_values("hr").iterrows():
            ts = row["timestamp"]
            hr = int(row["hr"])
            val, d_back, ref_ts = None, None, None
            for k in range(1, 31):
                cand = ts - pd.Timedelta(days=k)
                if cand in obs_series.index and pd.notna(obs_series.loc[cand]):
                    val = float(obs_series.loc[cand])
                    d_back = k
                    ref_ts = cand
                    break
            if val is None:
                hr_sub = obs_df[obs_df["hr"] == hr]["cnt"]
                val = float(hr_sub.mean()) if len(hr_sub) > 0 else global_mean
                fallback = "historical_hour_mean"
            else:
                fallback = "none" if d_back == 1 else f"walkback_{d_back}d"
            preds.append(val)
            traces.append({
                "method": "persistence",
                "reference_timestamp": ref_ts.strftime("%Y-%m-%d %H:%M") if ref_ts is not None else None,
                "days_back": d_back,
                "reference_value": round(val, 2),
                "fallback": fallback,
            })
        return np.asarray(preds, dtype=float), traces


class DailySeasonalNaive(BaseBaselineModel):
    """Same hour from the previous calendar day (t - 24h) with documented fallback."""

    name = "Daily Seasonal Naive"

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        obs_df = history_df[history_df["is_observed"]]
        global_mean = float(obs_df["cnt"].mean())
        preds, traces = [], []

        for _, row in target_day_df.sort_values("hr").iterrows():
            ts = row["timestamp"]
            hr = int(row["hr"])
            val, d_back, ref_ts = _lookup_same_hour_prior(history_df, ts, [1, 2, 3, 7])
            if val is None:
                hr_sub = obs_df[obs_df["hr"] == hr]["cnt"]
                val = float(hr_sub.mean()) if len(hr_sub) > 0 else global_mean
                fallback = "historical_hour_mean"
            else:
                fallback = "none" if d_back == 1 else f"lag_{d_back*24}h_fallback"
            preds.append(val)
            traces.append({
                "method": "daily_seasonal_naive",
                "reference_timestamp": ref_ts.strftime("%Y-%m-%d %H:%M") if ref_ts is not None else None,
                "days_back": d_back,
                "reference_value": round(val, 2),
                "fallback": fallback,
            })
        return np.asarray(preds, dtype=float), traces


class WeeklySeasonalNaive(BaseBaselineModel):
    """Same hour from the previous week (t - 168h) with documented fallback."""

    name = "Weekly Seasonal Naive"

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        obs_df = history_df[history_df["is_observed"]]
        global_mean = float(obs_df["cnt"].mean())
        preds, traces = [], []

        for _, row in target_day_df.sort_values("hr").iterrows():
            ts = row["timestamp"]
            hr = int(row["hr"])
            wd = int(row["weekday"])
            val, d_back, ref_ts = _lookup_same_hour_prior(history_df, ts, [7, 14, 21, 1])
            if val is None:
                sub = obs_df[(obs_df["hr"] == hr) & (obs_df["weekday"] == wd)]["cnt"]
                val = float(sub.mean()) if len(sub) > 0 else global_mean
                fallback = "historical_same_hour_weekday_mean"
            else:
                fallback = "none" if d_back == 7 else f"lag_{d_back*24}h_fallback"
            preds.append(val)
            traces.append({
                "method": "weekly_seasonal_naive",
                "reference_timestamp": ref_ts.strftime("%Y-%m-%d %H:%M") if ref_ts is not None else None,
                "days_back": d_back,
                "reference_value": round(val, 2),
                "fallback": fallback,
            })
        return np.asarray(preds, dtype=float), traces


class MovingAverageBaseline(BaseBaselineModel):
    """7-day trailing same-hour moving average strictly before forecast origin."""

    name = "Moving Average (7d Same-Hour)"

    def __init__(self, window_days: int = 7) -> None:
        self.window_days = window_days

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        obs_df = history_df[history_df["is_observed"]]
        obs_series = obs_df.set_index("timestamp")["cnt"]
        global_mean = float(obs_df["cnt"].mean())
        preds, traces = [], []

        for _, row in target_day_df.sort_values("hr").iterrows():
            ts = row["timestamp"]
            hr = int(row["hr"])
            contributing = []
            for d_back in range(1, self.window_days + 1):
                cand = ts - pd.Timedelta(days=d_back)
                if cand in obs_series.index and pd.notna(obs_series.loc[cand]):
                    contributing.append((cand.strftime("%Y-%m-%d %H:%M"), float(obs_series.loc[cand])))
            if len(contributing) > 0:
                val = float(np.mean([v for _, v in contributing]))
                fallback = "none" if len(contributing) == self.window_days else f"partial_{len(contributing)}_of_{self.window_days}"
            else:
                hr_sub = obs_df[obs_df["hr"] == hr]["cnt"]
                val = float(hr_sub.mean()) if len(hr_sub) > 0 else global_mean
                fallback = "historical_hour_mean"
            preds.append(val)
            traces.append({
                "method": "moving_average_7d_same_hour",
                "n_contributing": len(contributing),
                "contributing_observations": contributing,
                "reference_value": round(val, 2),
                "fallback": fallback,
            })
        return np.asarray(preds, dtype=float), traces


class SeasonalMovingAverageBaseline(BaseBaselineModel):
    """Mean of the past 4 occurrences of the same hour and same weekday."""

    name = "Seasonal Moving Average (4w)"

    def __init__(self, n_weeks: int = 4) -> None:
        self.n_weeks = n_weeks

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        obs_df = history_df[history_df["is_observed"]]
        obs_series = obs_df.set_index("timestamp")["cnt"]
        global_mean = float(obs_df["cnt"].mean())
        preds, traces = [], []

        for _, row in target_day_df.sort_values("hr").iterrows():
            ts = row["timestamp"]
            hr = int(row["hr"])
            wd = int(row["weekday"])
            contributing = []
            for w in range(1, self.n_weeks + 1):
                cand = ts - pd.Timedelta(days=7 * w)
                if cand in obs_series.index and pd.notna(obs_series.loc[cand]):
                    contributing.append((cand.strftime("%Y-%m-%d %H:%M"), float(obs_series.loc[cand])))
            if len(contributing) > 0:
                val = float(np.mean([v for _, v in contributing]))
                fallback = "none" if len(contributing) == self.n_weeks else f"partial_{len(contributing)}_of_{self.n_weeks}"
            else:
                sub = obs_df[(obs_df["hr"] == hr) & (obs_df["weekday"] == wd)]["cnt"]
                val = float(sub.mean()) if len(sub) > 0 else global_mean
                fallback = "historical_same_hour_weekday_mean"
            preds.append(val)
            traces.append({
                "method": "seasonal_moving_average_4w",
                "n_contributing": len(contributing),
                "contributing_observations": contributing,
                "reference_value": round(val, 2),
                "fallback": fallback,
            })
        return np.asarray(preds, dtype=float), traces


def get_all_baselines() -> List[BaseBaselineModel]:
    """Return ordered list of all Category A baseline models."""
    return [
        PersistenceBaseline(),
        DailySeasonalNaive(),
        WeeklySeasonalNaive(),
        MovingAverageBaseline(window_days=7),
        SeasonalMovingAverageBaseline(n_weeks=4),
    ]


def run_baseline_rolling(
    model: BaseBaselineModel,
    grid_df: pd.DataFrame,
    target_dates: List[pd.Timestamp],
) -> Tuple[pd.DataFrame, float]:
    """Run rolling 24h forecast across target_dates for a baseline model."""
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    for td in target_dates:
        td_norm = pd.Timestamp(td).normalize()
        origin = td_norm - pd.Timedelta(hours=1)
        history_df = grid_df[grid_df["date"] < td_norm]
        target_day_df = grid_df[grid_df["date"] == td_norm].sort_values("hr")

        preds, traces = model.predict_day(history_df, target_day_df)
        for idx, (_, row) in enumerate(target_day_df.iterrows()):
            actual_val = float(row["cnt"]) if bool(row["is_observed"]) else np.nan
            pred_val = float(max(0.0, preds[idx]))
            records.append({
                "forecast_date": td_norm.strftime("%Y-%m-%d"),
                "forecast_origin": origin.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": row["timestamp"],
                "hour": int(row["hr"]),
                "model_name": model.name,
                "model_category": model.category,
                "predicted": pred_val,
                "actual": actual_val,
                "is_observed": bool(row["is_observed"]),
                "abs_error": abs(pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                "signed_error": (pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                "trace": traces[idx],
            })
    elapsed = time.perf_counter() - t0
    return pd.DataFrame(records), float(elapsed)
