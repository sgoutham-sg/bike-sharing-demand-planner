"""Honest uncertainty quantification: chronological conformal intervals and forecast-time rarity detection."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def assign_hour_band(hour: int) -> str:
    if 0 <= hour <= 5:
        return "night_0_5"
    if 6 <= hour <= 10:
        return "morning_6_10"
    if 11 <= hour <= 15:
        return "midday_11_15"
    if 16 <= hour <= 20:
        return "evening_16_20"
    return "late_21_23"


def fit_conformal_calibrator(
    val_preds_df: pd.DataFrame,
    alpha: float = 0.10,
    min_stratum_samples: int = 20,
) -> Dict[str, Any]:
    """Calibrate split-conformal residual half-widths on chronological validation predictions.

    Uses finite-sample conformal quantile ceil((n + 1)*(1 - alpha)) / n stratified by
    (workingday, hour_band) when sufficient calibration observations exist, falling
    back to hour_band and global residual quantiles otherwise.
    """
    valid = val_preds_df[val_preds_df["is_observed"] & val_preds_df["actual"].notna()].copy()
    if len(valid) == 0:
        raise ValueError("No valid calibration observations available.")

    valid["abs_err"] = np.abs(valid["predicted"] - valid["actual"])
    valid["hour_band"] = valid["hour"].astype(int).map(assign_hour_band)

    def _conformal_q(arr: np.ndarray) -> float:
        n = len(arr)
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
        return float(np.quantile(arr, q_level, method="higher")) if n > 0 else 0.0

    global_q = _conformal_q(valid["abs_err"].to_numpy())
    band_q: Dict[str, float] = {}
    for band, grp in valid.groupby("hour_band"):
        band_q[str(band)] = _conformal_q(grp["abs_err"].to_numpy()) if len(grp) >= min_stratum_samples else global_q

    strata_q: Dict[str, float] = {}
    if "workingday" in valid.columns:
        for (wd, band), grp in valid.groupby(["workingday", "hour_band"]):
            key = f"{int(wd)}_{band}"
            if len(grp) >= min_stratum_samples:
                strata_q[key] = _conformal_q(grp["abs_err"].to_numpy())
            else:
                strata_q[key] = band_q.get(str(band), global_q)

    return {
        "alpha": alpha,
        "nominal_coverage_pct": round(100.0 * (1.0 - alpha), 1),
        "n_calibration_obs": int(len(valid)),
        "global_half_width": round(global_q, 2),
        "band_half_widths": {k: round(v, 2) for k, v in band_q.items()},
        "strata_half_widths": {k: round(v, 2) for k, v in strata_q.items()},
        "assumptions": (
            "Conformal intervals calibrate residual quantiles from chronological out-of-sample "
            "validation predictions (2012-11-06 to 2012-12-03) stratified by working-day status "
            "and time-of-day band. Coverage relies on approximate stationarity of error distributions "
            "between November and December and is not a guaranteed confidence interval under sudden "
            "weather shocks or rare holidays."
        ),
    }


def apply_conformal_intervals(
    pred_df: pd.DataFrame,
    calibrator: Dict[str, Any],
    grid_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach pi_lower and pi_upper columns to prediction DataFrame."""
    df = pred_df.copy()
    cal_map = grid_df[["dteday", "workingday"]].drop_duplicates("dteday")
    df = df.merge(cal_map, left_on="forecast_date", right_on="dteday", how="left")
    if "dteday" in df.columns:
        df = df.drop(columns=["dteday"])

    strata_q = calibrator.get("strata_half_widths", {})
    band_q = calibrator.get("band_half_widths", {})
    global_q = float(calibrator["global_half_width"])

    half_widths = []
    for _, row in df.iterrows():
        band = assign_hour_band(int(row["hour"]))
        wd = row.get("workingday", np.nan)
        if pd.notna(wd):
            hw = strata_q.get(f"{int(wd)}_{band}", band_q.get(band, global_q))
        else:
            hw = band_q.get(band, global_q)
        half_widths.append(float(hw))

    hw_arr = np.asarray(half_widths, dtype=float)
    df["pi_lower"] = np.clip(df["predicted"].to_numpy(dtype=float) - hw_arr, 0.0, None)
    df["pi_upper"] = df["predicted"].to_numpy(dtype=float) + hw_arr
    df["pi_half_width"] = hw_arr
    if "workingday" not in pred_df.columns and "workingday" in df.columns:
        df = df.drop(columns=["workingday"])
    return df


def assess_forecast_time_uncertainty(
    grid_df: pd.DataFrame,
    target_date: pd.Timestamp,
) -> Dict[str, Any]:
    """Evaluate unusual-day signals using ONLY information known before target_date.

    Never reads target-day weather or target-day rental counts.
    """
    td = pd.Timestamp(target_date).normalize()
    history = grid_df[(grid_df["date"] < td) & (grid_df["is_observed"])].copy()
    target_cal = grid_df[grid_df["date"] == td].sort_values("hr")

    if len(target_cal) == 0:
        raise ValueError(f"Target date {td.date()} not in canonical grid.")

    holiday = int(target_cal["holiday"].iloc[0])
    workingday = int(target_cal["workingday"].iloc[0])
    weekday = int(target_cal["weekday"].iloc[0])
    season = int(target_cal["season"].iloc[0])

    # Count comparable historical days prior to origin
    hist_days = history.groupby("date", as_index=False).agg(
        daily_cnt=("cnt", "sum"),
        obs_hours=("cnt", "count"),
        holiday=("holiday", "first"),
        workingday=("workingday", "first"),
        weekday=("weekday", "first"),
        season=("season", "first"),
    )
    # Normalize incomplete historical days to 24h equivalent for z-score stability
    hist_days["daily_avg_hr"] = hist_days["daily_cnt"] / hist_days["obs_hours"].clip(lower=1)

    n_hist_holidays = int((hist_days["holiday"] == 1).sum())
    n_hist_holiday_same_season = int(((hist_days["holiday"] == 1) & (hist_days["season"] == season)).sum())
    n_comparable_days = int(((hist_days["workingday"] == workingday) & (hist_days["season"] == season)).sum())

    # Recent pre-origin demand shift: compare yesterday (D-1) vs prior 28 days (D-29..D-2)
    prev_day = td - pd.Timedelta(days=1)
    prev_row = hist_days[hist_days["date"] == prev_day]
    recent_28 = hist_days[(hist_days["date"] >= td - pd.Timedelta(days=29)) & (hist_days["date"] < prev_day)]

    prev_day_z = 0.0
    if len(prev_row) > 0 and len(recent_28) >= 7:
        mu = float(recent_28["daily_avg_hr"].mean())
        sd = float(recent_28["daily_avg_hr"].std())
        if sd > 1e-6:
            prev_day_z = (float(prev_row["daily_avg_hr"].iloc[0]) - mu) / sd

    # Check if key reference lags (yesterday or 7 days ago) had missing observations
    prev_week = td - pd.Timedelta(days=7)
    n_missing_lag_24h = int(24 - grid_df[(grid_df["date"] == prev_day) & (grid_df["is_observed"])].shape[0])
    n_missing_lag_168h = int(24 - grid_df[(grid_df["date"] == prev_week) & (grid_df["is_observed"])].shape[0])

    reasons: List[str] = []
    if holiday == 1:
        reasons.append(
            f"Public holiday with limited comparable history ({n_hist_holidays} historical holidays total, "
            f"{n_hist_holiday_same_season} in the same season)."
        )
    if abs(prev_day_z) >= 1.75:
        direction = "sharply higher" if prev_day_z > 0 else "sharply lower"
        reasons.append(
            f"Pre-origin demand on {(prev_day).strftime('%Y-%m-%d')} was {direction} than the prior 28-day norm (z = {prev_day_z:+.2f})."
        )
    if n_missing_lag_24h > 0 or n_missing_lag_168h > 0:
        reasons.append(
            f"Historical lag reference has missing slots (yesterday missing: {n_missing_lag_24h}h, one week ago missing: {n_missing_lag_168h}h)."
        )

    is_unusual = len(reasons) > 0
    status = "Caution" if is_unusual else "Normal"

    if is_unusual:
        operator_message = (
            "Caution: " + " ".join(reasons) + " Actual demand may differ substantially from the estimate."
        )
    else:
        operator_message = (
            "The forecast follows patterns frequently observed in the historical data "
            f"({n_comparable_days} comparable same-season days in history)."
        )

    weather_limitation = (
        "The forecast does not include an actual future weather observation. "
        "Unexpected weather changes (rain, snow, or sharp temperature shifts) may affect demand."
    )

    return {
        "date": td.strftime("%Y-%m-%d"),
        "status": status,
        "is_unusual": is_unusual,
        "holiday": holiday,
        "workingday": workingday,
        "weekday": weekday,
        "n_comparable_same_season_days": n_comparable_days,
        "n_hist_holidays": n_hist_holidays,
        "prev_day_zscore": round(float(prev_day_z), 3),
        "n_missing_lag_24h": n_missing_lag_24h,
        "n_missing_lag_168h": n_missing_lag_168h,
        "reasons": reasons,
        "operator_message": operator_message,
        "weather_limitation": weather_limitation,
    }
