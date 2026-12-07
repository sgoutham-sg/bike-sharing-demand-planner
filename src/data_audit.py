"""Comprehensive dataset audit for hour.csv and day.csv."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_preprocessing import (
    build_canonical_hourly_grid,
    get_split_dates,
    load_raw_datasets,
)


def _iqr_outlier_summary(series: pd.Series) -> Dict[str, Any]:
    s = series.dropna()
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = max(0.0, q1 - 1.5 * iqr)
    n_high = int((s > upper_fence).sum())
    n_low = int((s < lower_fence).sum())
    return {
        "q1": round(q1, 3),
        "median": round(float(s.median()), 3),
        "q3": round(q3, 3),
        "iqr": round(iqr, 3),
        "upper_fence": round(upper_fence, 3),
        "p95": round(float(s.quantile(0.95)), 3),
        "p99": round(float(s.quantile(0.99)), 3),
        "max": round(float(s.max()), 3),
        "n_above_upper_fence": n_high,
        "pct_above_upper_fence": round(100.0 * n_high / len(s), 3),
        "n_below_lower_fence": n_low,
    }


def run_data_audit(save_json: bool = True) -> Dict[str, Any]:
    """Execute full programmatic audit of hour.csv and day.csv."""
    cfg = load_config()
    hour_df, day_df = load_raw_datasets()
    grid_df = build_canonical_hourly_grid(hour_df, day_df)
    splits = get_split_dates(cfg)

    hour_dt = pd.to_datetime(hour_df["dteday"]) + pd.to_timedelta(hour_df["hr"], unit="h")
    missing_rows = grid_df[~grid_df["is_observed"]]
    missing_ts = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in missing_rows["timestamp"]]

    test_mask = (grid_df["date"] >= splits["test_start"]) & (grid_df["date"] <= splits["test_end"])
    val_mask = (grid_df["date"] >= splits["val_start"]) & (grid_df["date"] <= splits["val_end"])
    missing_test_ts = [
        ts.strftime("%Y-%m-%d %H:%M:%S")
        for ts in grid_df.loc[test_mask & (~grid_df["is_observed"]), "timestamp"]
    ]
    missing_val_ts = [
        ts.strftime("%Y-%m-%d %H:%M:%S")
        for ts in grid_df.loc[val_mask & (~grid_df["is_observed"]), "timestamp"]
    ]

    # Daily consistency check between sum of hourly cnt and day.csv cnt
    hourly_daily_sum = hour_df.groupby("dteday")["cnt"].sum().rename("hour_sum")
    day_check = day_df[["dteday", "cnt"]].merge(hourly_daily_sum, on="dteday", how="left")
    day_check["diff"] = day_check["cnt"] - day_check["hour_sum"]
    day_mismatch_count = int((day_check["diff"] != 0).sum())

    # Feature distributions
    num_features = ["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]
    feature_stats = {}
    for col in num_features:
        s = hour_df[col]
        feature_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
        }

    # Hourly patterns (workingday vs non-workingday)
    hourly_patterns = {}
    for wd in [0, 1]:
        sub = hour_df[hour_df["workingday"] == wd].groupby("hr")["cnt"].agg(["mean", "median", "std"])
        hourly_patterns[f"workingday_{wd}"] = {
            int(hr): {
                "mean": round(float(row["mean"]), 2),
                "median": round(float(row["median"]), 2),
                "std": round(float(row["std"]), 2),
            }
            for hr, row in sub.iterrows()
        }

    # Seasonal trends
    season_names = {1: "Spring (Dec 21-Mar 20)", 2: "Summer (Mar 21-Jun 20)", 3: "Fall (Jun 21-Sep 22)", 4: "Winter (Sep 23-Dec 20)"}
    seasonal_hourly = (
        hour_df.groupby("season")["cnt"].agg(["count", "mean", "median", "std"]).to_dict("index")
    )
    seasonal_summary = {
        season_names.get(int(k), str(k)): {
            "count": int(v["count"]),
            "mean": round(float(v["mean"]), 2),
            "median": round(float(v["median"]), 2),
            "std": round(float(v["std"]), 2),
        }
        for k, v in seasonal_hourly.items()
    }

    # Weekday / weekend differences
    weekday_summary = (
        hour_df.groupby("weekday")["cnt"].agg(["count", "mean", "median", "std"]).to_dict("index")
    )
    weekday_names = {0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"}
    weekday_patterns = {
        weekday_names[int(k)]: {
            "count": int(v["count"]),
            "mean": round(float(v["mean"]), 2),
            "median": round(float(v["median"]), 2),
            "std": round(float(v["std"]), 2),
        }
        for k, v in weekday_summary.items()
    }

    # Year-over-year growth (2011 vs 2012)
    yoy = hour_df.groupby("yr")["cnt"].agg(["count", "mean", "median", "sum"]).to_dict("index")
    yoy_summary = {
        ("2011" if int(k) == 0 else "2012"): {
            "count": int(v["count"]),
            "mean": round(float(v["mean"]), 2),
            "median": round(float(v["median"]), 2),
            "total_rentals": int(v["sum"]),
        }
        for k, v in yoy.items()
    }

    # Missing dates grouped
    missing_by_date = (
        missing_rows.groupby("dteday")["hr"]
        .apply(lambda x: sorted([int(h) for h in x]))
        .to_dict()
    )

    audit: Dict[str, Any] = {
        "dimensions": {
            "hour_rows": int(hour_df.shape[0]),
            "hour_cols": int(hour_df.shape[1]),
            "hour_columns": list(hour_df.columns),
            "day_rows": int(day_df.shape[0]),
            "day_cols": int(day_df.shape[1]),
            "day_columns": list(day_df.columns),
            "canonical_grid_slots": int(len(grid_df)),
        },
        "dtypes": {
            "hour": {col: str(dt) for col, dt in hour_df.dtypes.items()},
            "day": {col: str(dt) for col, dt in day_df.dtypes.items()},
        },
        "data_quality": {
            "hour_null_counts": {col: int(v) for col, v in hour_df.isna().sum().items()},
            "day_null_counts": {col: int(v) for col, v in day_df.isna().sum().items()},
            "hour_duplicate_rows": int(hour_df.duplicated().sum()),
            "hour_duplicate_timestamps": int(hour_dt.duplicated().sum()),
            "day_duplicate_rows": int(day_df.duplicated().sum()),
            "day_duplicate_dates": int(day_df["dteday"].duplicated().sum()),
            "cnt_equals_casual_plus_registered_hour": bool((hour_df["cnt"] == hour_df["casual"] + hour_df["registered"]).all()),
            "cnt_equals_casual_plus_registered_day": bool((day_df["cnt"] == day_df["casual"] + day_df["registered"]).all()),
            "day_vs_hour_sum_mismatches": day_mismatch_count,
        },
        "date_coverage": {
            "hour_min_date": str(hour_df["dteday"].min()),
            "hour_max_date": str(hour_df["dteday"].max()),
            "hour_unique_days": int(hour_df["dteday"].nunique()),
            "day_min_date": str(day_df["dteday"].min()),
            "day_max_date": str(day_df["dteday"].max()),
            "day_unique_days": int(day_df["dteday"].nunique()),
            "train_period": f"{cfg['splits']['train_start']} to {cfg['splits']['train_end']}",
            "validation_period": f"{cfg['splits']['val_start']} to {cfg['splits']['val_end']}",
            "test_period": f"{cfg['splits']['test_start']} to {cfg['splits']['test_end']}",
        },
        "missing_timestamps": {
            "total_expected_slots": int(len(grid_df)),
            "total_observed_slots": int(grid_df["is_observed"].sum()),
            "total_missing_slots": int((~grid_df["is_observed"]).sum()),
            "validation_expected_slots": int(val_mask.sum()),
            "validation_observed_slots": int(grid_df.loc[val_mask, "is_observed"].sum()),
            "validation_missing_timestamps": missing_val_ts,
            "test_expected_slots": int(test_mask.sum()),
            "test_observed_slots": int(grid_df.loc[test_mask, "is_observed"].sum()),
            "test_missing_timestamps": missing_test_ts,
            "missing_dates_hours": missing_by_date,
            "all_missing_timestamps": missing_ts,
        },
        "target_distribution": {
            "hourly_cnt": feature_stats["cnt"],
            "hourly_outliers": _iqr_outlier_summary(hour_df["cnt"]),
            "daily_cnt": {
                "mean": round(float(day_df["cnt"].mean()), 2),
                "std": round(float(day_df["cnt"].std()), 2),
                "min": int(day_df["cnt"].min()),
                "median": round(float(day_df["cnt"].median()), 2),
                "max": int(day_df["cnt"].max()),
            },
            "daily_outliers": _iqr_outlier_summary(day_df["cnt"]),
        },
        "feature_distributions": feature_stats,
        "hourly_patterns": hourly_patterns,
        "seasonal_trends": seasonal_summary,
        "weekday_patterns": weekday_patterns,
        "year_over_year": yoy_summary,
    }

    if save_json:
        out_dir = resolve_path(cfg["paths"]["results_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "dataset_audit.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)

    return audit


if __name__ == "__main__":
    report = run_data_audit(save_json=True)
    print("Dataset Audit Completed:")
    print(f"  hour.csv: {report['dimensions']['hour_rows']} rows x {report['dimensions']['hour_cols']} cols")
    print(f"  day.csv : {report['dimensions']['day_rows']} rows x {report['dimensions']['day_cols']} cols")
    print(f"  Missing hourly slots: {report['missing_timestamps']['total_missing_slots']} / {report['missing_timestamps']['total_expected_slots']}")
    print(f"  Test observed slots : {report['missing_timestamps']['test_observed_slots']} / {report['missing_timestamps']['test_expected_slots']}")
    print(f"  Test missing slots  : {report['missing_timestamps']['test_missing_timestamps']}")
    print(f"  Day vs sum(hour) mismatches: {report['data_quality']['day_vs_hour_sum_mismatches']}")
