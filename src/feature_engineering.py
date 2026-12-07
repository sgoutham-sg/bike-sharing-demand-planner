"""Forecast-origin-aware feature engineering module.

All lag and rolling demand features for a target calendar date D strictly use
observations up to the forecast origin (D - 1 day, 23:00:00). Future weather
observations (temp, atemp, hum, windspeed, weathersit) and target decomposition
columns (casual, registered) are strictly excluded from deployment-valid features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd


CALENDAR_BASE_COLS = [
    "hr",
    "weekday",
    "mnth",
    "season",
    "yr",
    "holiday",
    "workingday",
    "is_weekend",
]

CYCLICAL_COLS = [
    "hr_sin",
    "hr_cos",
    "weekday_sin",
    "weekday_cos",
    "mnth_sin",
    "mnth_cos",
]

DOMAIN_COLS = [
    "is_rush_hour",
    "is_morning_rush",
    "is_evening_rush",
    "is_weekend_midday",
    "workingday_x_hr",
]

LAG_24_ONLY = ["lag_24h"]
LAG_24_48 = ["lag_24h", "lag_48h"]
LAG_24_48_168 = ["lag_24h", "lag_48h", "lag_168h"]

ROLLING_SUMMARY_COLS = [
    "lag_336h",
    "rolling_mean_7d_same_hour",
    "rolling_std_7d_same_hour",
    "rolling_mean_28d_same_hour",
    "rolling_mean_24h_prev_day",
    "rolling_mean_7d_overall",
    "trend_7d_vs_28d_same_hour",
    "same_hour_same_workingday_mean_28d",
]

# Non-deployable research-only oracle weather columns
ORACLE_WEATHER_COLS = ["temp", "atemp", "hum", "windspeed", "weathersit"]


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration controlling feature groups for systematic ablation/tuning."""

    lags: Tuple[int, ...] = (24, 48, 168)
    include_rolling_summaries: bool = True
    include_cyclical: bool = True
    include_numeric_calendar: bool = True
    include_domain_interactions: bool = True
    include_oracle_weather: bool = False  # NEVER True for deployable models


HUMAN_FEATURE_NAMES: Dict[str, str] = {
    "hr": "Hour of the day",
    "hr_sin": "Time-of-day cyclical rhythm (sine)",
    "hr_cos": "Time-of-day cyclical rhythm (cosine)",
    "weekday": "Day of the week",
    "weekday_sin": "Weekly cyclical pattern (sine)",
    "weekday_cos": "Weekly cyclical pattern (cosine)",
    "mnth": "Calendar month",
    "mnth_sin": "Seasonal month cycle (sine)",
    "mnth_cos": "Seasonal month cycle (cosine)",
    "season": "Season of the year",
    "yr": "Year-over-year system growth (2012 vs 2011)",
    "holiday": "Public holiday status",
    "workingday": "Working day vs weekend/holiday status",
    "is_weekend": "Weekend status",
    "is_rush_hour": "Working-day commute peak window",
    "is_morning_rush": "Morning commute window (7-9 AM on working days)",
    "is_evening_rush": "Evening commute window (5-7 PM on working days)",
    "is_weekend_midday": "Weekend/holiday midday window (10 AM-5 PM)",
    "workingday_x_hr": "Hour profile conditioned on working-day status",
    "lag_24h": "Same-hour demand yesterday",
    "lag_48h": "Same-hour demand two days ago",
    "lag_168h": "Same-hour demand one week ago",
    "lag_336h": "Same-hour demand two weeks ago",
    "rolling_mean_7d_same_hour": "7-day average demand at this hour",
    "rolling_std_7d_same_hour": "7-day demand variability at this hour",
    "rolling_mean_28d_same_hour": "28-day average demand at this hour",
    "rolling_mean_24h_prev_day": "Overall hourly demand level yesterday",
    "rolling_mean_7d_overall": "Overall hourly demand level over the past 7 days",
    "trend_7d_vs_28d_same_hour": "Recent 7-day vs 28-day demand trend at this hour",
    "same_hour_same_workingday_mean_28d": "Recent 28-day average at this hour on comparable (working/non-working) days",
}


def get_feature_columns(fcfg: FeatureConfig) -> List[str]:
    """Return ordered list of active feature columns for a FeatureConfig."""
    cols: List[str] = []
    if fcfg.include_numeric_calendar:
        cols.extend(CALENDAR_BASE_COLS)
    else:
        # Keep non-cyclical flags even when cyclical replaces hr/weekday/mnth
        cols.extend(["season", "yr", "holiday", "workingday", "is_weekend"])
    if fcfg.include_cyclical:
        cols.extend(CYCLICAL_COLS)
    if fcfg.include_domain_interactions:
        cols.extend(DOMAIN_COLS)
    for lag in fcfg.lags:
        cols.append(f"lag_{lag}h")
    if fcfg.include_rolling_summaries:
        cols.extend(ROLLING_SUMMARY_COLS)
    if fcfg.include_oracle_weather:
        cols.extend(ORACLE_WEATHER_COLS)
    return cols


def _add_calendar_and_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hr_sin"] = np.sin(2.0 * np.pi * out["hr"] / 24.0)
    out["hr_cos"] = np.cos(2.0 * np.pi * out["hr"] / 24.0)
    out["weekday_sin"] = np.sin(2.0 * np.pi * out["weekday"] / 7.0)
    out["weekday_cos"] = np.cos(2.0 * np.pi * out["weekday"] / 7.0)
    out["mnth_sin"] = np.sin(2.0 * np.pi * (out["mnth"] - 1) / 12.0)
    out["mnth_cos"] = np.cos(2.0 * np.pi * (out["mnth"] - 1) / 12.0)

    out["is_morning_rush"] = ((out["workingday"] == 1) & (out["hr"].isin([7, 8, 9]))).astype(int)
    out["is_evening_rush"] = ((out["workingday"] == 1) & (out["hr"].isin([17, 18, 19]))).astype(int)
    out["is_rush_hour"] = ((out["is_morning_rush"] == 1) | (out["is_evening_rush"] == 1)).astype(int)
    out["is_weekend_midday"] = ((out["workingday"] == 0) & (out["hr"].between(10, 17))).astype(int)
    out["workingday_x_hr"] = out["workingday"] * 24 + out["hr"]
    return out


def build_feature_matrix(grid_df: pd.DataFrame, fcfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Build full feature matrix on canonical grid using strictly origin-safe lags.

    Because the canonical grid has regular 1-hour spacing (17,544 consecutive hours)
    and every lag / rolling summary operates either at multiples of 24 hours within
    the same hour-of-day or over completed prior calendar days (date <= D - 1),
    no row on date D ever accesses any target observation from date >= D.
    """
    if fcfg is None:
        fcfg = FeatureConfig()

    df = grid_df.sort_values("timestamp").reset_index(drop=True).copy()
    df = _add_calendar_and_domain_features(df)

    # Same-hour lags (multiples of 24h guarantee lag timestamp is on date <= D - 1)
    for lag in sorted(set(list(fcfg.lags) + [24, 48, 168, 336])):
        if lag % 24 != 0:
            raise ValueError(f"Lag {lag}h is not a multiple of 24h and could leak same-day hours.")
        df[f"lag_{lag}h"] = df["cnt"].shift(lag)

    # Same-hour rolling statistics across previous days [D-k .. D-1]
    # Shift by 24h ensures window ends at (D-1, hr)
    shifted_same_hr = df.groupby("hr")["cnt"].shift(1)  # 1 day prior at same hour
    df["rolling_mean_7d_same_hour"] = (
        shifted_same_hr.groupby(df["hr"])
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
    )
    df["rolling_std_7d_same_hour"] = (
        shifted_same_hr.groupby(df["hr"])
        .transform(lambda s: s.rolling(window=7, min_periods=2).std())
    )
    df["rolling_mean_28d_same_hour"] = (
        shifted_same_hr.groupby(df["hr"])
        .transform(lambda s: s.rolling(window=28, min_periods=1).mean())
    )
    df["trend_7d_vs_28d_same_hour"] = (
        df["rolling_mean_7d_same_hour"] - df["rolling_mean_28d_same_hour"]
    )

    # Day-level trailing summaries computed strictly from completed prior days
    daily_means = df.groupby("date")["cnt"].mean().sort_index()
    prev_day_mean = daily_means.shift(1)
    rolling_7d_overall = daily_means.shift(1).rolling(window=7, min_periods=1).mean()
    df["rolling_mean_24h_prev_day"] = df["date"].map(prev_day_mean)
    df["rolling_mean_7d_overall"] = df["date"].map(rolling_7d_overall)

    # Same-hour, same-workingday rolling 28-day mean strictly prior to date D
    # Build per (hr, workingday) date-ordered series
    df["same_hour_same_workingday_mean_28d"] = np.nan
    for (hr_val, wd_val), idx in df.groupby(["hr", "workingday"]).groups.items():
        sub_cnt = df.loc[idx, "cnt"]
        # Shift by 1 occurrence in this (hr, workingday) series, take up to 20 prior matching days (~28 cal days)
        window_n = 20 if wd_val == 1 else 8
        vals = sub_cnt.shift(1).rolling(window=window_n, min_periods=1).mean()
        df.loc[idx, "same_hour_same_workingday_mean_28d"] = vals

    return df


def build_features_for_origin(
    grid_df: pd.DataFrame,
    target_date: pd.Timestamp,
    fcfg: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Construct features for the 24 hours of target_date using ONLY data < target_date.

    Explicitly truncates target values on >= target_date to NaN before feature
    calculation so it is structurally impossible to read target-day observations.
    """
    if fcfg is None:
        fcfg = FeatureConfig()
    target_date = pd.Timestamp(target_date).normalize()

    truncated = grid_df[grid_df["date"] <= target_date].copy()
    # Mask out all targets and weather on target_date itself
    mask_target = truncated["date"] >= target_date
    for col in ["cnt", "casual", "registered", "temp", "atemp", "hum", "windspeed", "weathersit"]:
        if col in truncated.columns:
            truncated.loc[mask_target, col] = np.nan

    feat_df = build_feature_matrix(truncated, fcfg=fcfg)
    day_rows = feat_df[feat_df["date"] == target_date].sort_values("hr").reset_index(drop=True)
    # Restore ground-truth cnt/observed flag on target_date ONLY for downstream evaluation bookkeeping
    orig_day = grid_df[grid_df["date"] == target_date].sort_values("hr").reset_index(drop=True)
    day_rows["cnt"] = orig_day["cnt"].values
    day_rows["is_observed"] = orig_day["is_observed"].values
    for col in ORACLE_WEATHER_COLS:
        if fcfg.include_oracle_weather and col in orig_day.columns:
            day_rows[col] = orig_day[col].values
    return day_rows
