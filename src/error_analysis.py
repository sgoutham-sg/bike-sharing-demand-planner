"""Post-event failure and error analysis module.

Clearly separates what was known at forecast origin from post-event
observations (actual weather and actual demand) obtained after the forecast
day concluded.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation import compute_metrics_array
from src.uncertainty import assess_forecast_time_uncertainty


WEATHERSIT_LABELS = {
    1: "1: Clear / Partly Cloudy",
    2: "2: Mist / Cloudy",
    3: "3: Light Rain / Snow",
    4: "4: Heavy Rain / Ice / Fog",
}


def run_error_analysis(
    test_forecasts_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    selected_model_name: str,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Perform comprehensive error and failure analysis on held-out test forecasts."""
    sub = test_forecasts_df[test_forecasts_df["model_name"] == selected_model_name].copy()
    sub["timestamp"] = pd.to_datetime(sub["timestamp"])

    # Join calendar (known at forecast time) and post-event actual weather (retrospective only!)
    meta_cols = [
        "timestamp",
        "season",
        "holiday",
        "weekday",
        "workingday",
        "is_weekend",
        "weathersit",
        "temp",
        "hum",
        "windspeed",
    ]
    drop_existing = [c for c in meta_cols if c != "timestamp" and c in sub.columns]
    if drop_existing:
        sub = sub.drop(columns=drop_existing)
    merged = sub.merge(grid_df[meta_cols], on="timestamp", how="left")
    valid = merged[merged["is_observed"] & merged["actual"].notna()].copy()

    # Check interval coverage per row
    if "pi_lower" in valid.columns and "pi_upper" in valid.columns:
        valid["outside_pi"] = (valid["actual"] < valid["pi_lower"]) | (valid["actual"] > valid["pi_upper"])
    else:
        valid["outside_pi"] = False

    # Forecast-time uncertainty status per date
    date_uncertainty = {}
    for d_str in sorted(merged["forecast_date"].unique()):
        date_uncertainty[d_str] = assess_forecast_time_uncertainty(grid_df, pd.Timestamp(d_str))

    valid["forecast_time_status"] = valid["forecast_date"].map(lambda d: date_uncertainty[d]["status"])
    valid["weather_label_post_event"] = valid["weathersit"].map(lambda w: WEATHERSIT_LABELS.get(int(w), "Unknown") if pd.notna(w) else "Unknown")
    season_map = {1: "1: Spring/Early Winter (Dec 21-Mar 20)", 2: "2: Summer", 3: "3: Fall", 4: "4: Late Fall/Winter (Sep 23-Dec 20)"}
    valid["season_label"] = valid["season"].map(lambda s: season_map.get(int(s), str(s)) if pd.notna(s) else "Unknown")

    def _day_type(r: pd.Series) -> str:
        if int(r["holiday"]) == 1:
            return "Holiday"
        if int(r["workingday"]) == 1:
            return "Working Day"
        return "Weekend"

    valid["day_type"] = valid.apply(_day_type, axis=1)

    # Hourly error summary
    hourly_rows = []
    for hr, grp in valid.groupby("hour"):
        m = compute_metrics_array(grp["actual"].to_numpy(), grp["predicted"].to_numpy())
        m["hour"] = int(hr)
        m["mean_actual"] = round(float(grp["actual"].mean()), 2)
        m["mean_predicted"] = round(float(grp["predicted"].mean()), 2)
        hourly_rows.append(m)
    hourly_err_df = pd.DataFrame(hourly_rows)

    # Daily error summary
    daily_rows = []
    for d_str, grp in valid.groupby("forecast_date"):
        obs_hrs = int(len(grp))
        act_sum = float(grp["actual"].sum())
        pred_matched_sum = float(grp["predicted"].sum())
        all_day = merged[merged["forecast_date"] == d_str]
        pred_full_sum = float(all_day["predicted"].sum())
        signed_err = pred_matched_sum - act_sum
        abs_err = abs(signed_err)
        mae_day = float(grp["abs_error"].mean())
        outside_cnt = int(grp["outside_pi"].sum())
        dom_weather = grp["weather_label_post_event"].mode().iloc[0] if len(grp) > 0 else "Unknown"
        mean_temp_c = float(grp["temp"].mean() * 41.0) if grp["temp"].notna().any() else np.nan
        unc = date_uncertainty[d_str]
        daily_rows.append({
            "forecast_date": d_str,
            "day_type": grp["day_type"].iloc[0],
            "observed_hours": obs_hrs,
            "predicted_matched_total": round(pred_matched_sum, 1),
            "predicted_full_24h_total": round(pred_full_sum, 1),
            "actual_observed_total": round(act_sum, 1),
            "signed_daily_error": round(signed_err, 1),
            "abs_daily_error": round(abs_err, 1),
            "hourly_mae": round(mae_day, 2),
            "direction": "Overpredicted" if signed_err > 0 else "Underpredicted",
            "hours_outside_pi": outside_cnt,
            "forecast_time_status": unc["status"],
            "post_event_dominant_weather": dom_weather,
            "post_event_mean_temp_c": round(mean_temp_c, 1),
        })
    daily_err_df = pd.DataFrame(daily_rows).sort_values("forecast_date").reset_index(drop=True)

    # Segment breakdowns
    segment_rows = []
    for seg_col, seg_label in [
        ("day_type", "Day Type (Known at Forecast Time)"),
        ("season_label", "Calendar Season Segment"),
        ("forecast_time_status", "Forecast-Time Reliability Status"),
        ("weather_label_post_event", "Post-Event Weather Category (Retrospective Only)"),
    ]:
        for val, grp in valid.groupby(seg_col):
            m = compute_metrics_array(grp["actual"].to_numpy(), grp["predicted"].to_numpy())
            m["segment_group"] = seg_label
            m["segment_value"] = str(val)
            m["pct_outside_pi"] = round(100.0 * float(grp["outside_pi"].mean()), 1)
            segment_rows.append(m)
    segment_df = pd.DataFrame(segment_rows)

    # Identify top 3 worst-MAE days for structured failure case studies
    worst_days = daily_err_df.sort_values("hourly_mae", ascending=False).head(3)
    case_studies: List[Dict[str, Any]] = []
    for _, wd in worst_days.iterrows():
        d_str = wd["forecast_date"]
        unc = date_uncertainty[d_str]
        day_hrs = valid[valid["forecast_date"] == d_str]
        rain_hrs = int((day_hrs["weathersit"] >= 3).sum())
        case_studies.append({
            "date": d_str,
            "day_type": wd["day_type"],
            "hourly_mae": wd["hourly_mae"],
            "signed_daily_error": wd["signed_daily_error"],
            "direction": wd["direction"],
            "hours_outside_pi": int(wd["hours_outside_pi"]),
            "what_model_knew_at_origin": (
                f"Calendar type={wd['day_type']}, forecast-time status={unc['status']}. "
                + (" ".join(unc["reasons"]) if unc["reasons"] else "No calendar/pre-origin anomaly flagged.")
            ),
            "what_actually_happened": (
                f"Observed {wd['actual_observed_total']:,.0f} rentals vs {wd['predicted_matched_total']:,.0f} predicted "
                f"({wd['direction'].lower()} by {abs(wd['signed_daily_error']):,.0f} rentals; {wd['hours_outside_pi']}h outside PI)."
            ),
            "post_event_retrospective_context": (
                f"Post-event weather log shows dominant '{wd['post_event_dominant_weather']}', "
                f"mean temperature {wd['post_event_mean_temp_c']:.1f}°C, and {rain_hrs}h with precipitation/snow (weathersit>=3)."
            ),
            "what_remains_unknown": (
                "Local non-weather events (e.g., transit disruptions, road closures, unscheduled school/office closures) "
                "are not recorded in the UCI dataset and cannot be confirmed from weather logs alone."
            ),
        })

    if save_outputs:
        cfg = load_config()
        out_dir = resolve_path(cfg["paths"]["results_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        daily_err_df.to_csv(out_dir / "error_analysis.csv", index=False)
        hourly_err_df.to_csv(out_dir / "error_analysis_hourly.csv", index=False)
        segment_df.to_csv(out_dir / "error_analysis_segments.csv", index=False)
        with open(out_dir / "failure_case_studies.json", "w", encoding="utf-8") as f:
            json.dump(case_studies, f, indent=2)

    return {
        "selected_model": selected_model_name,
        "daily": daily_err_df,
        "hourly": hourly_err_df,
        "segments": segment_df,
        "case_studies": case_studies,
    }
