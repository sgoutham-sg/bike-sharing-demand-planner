"""Dataset preprocessing and canonical hourly grid construction.

Constructs a complete 17,544-slot hourly grid from 2011-01-01 00:00 to
2012-12-31 23:00 without zero-imputing missing target observations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path


def load_raw_datasets(
    hour_path: Path | str | None = None,
    day_path: Path | str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw hour.csv and day.csv datasets."""
    cfg = load_config()
    h_path = resolve_path(hour_path or cfg["paths"]["raw_hour_csv"])
    d_path = resolve_path(day_path or cfg["paths"]["raw_day_csv"])
    hour_df = pd.read_csv(h_path)
    day_df = pd.read_csv(d_path)
    return hour_df, day_df


def build_canonical_hourly_grid(
    hour_df: pd.DataFrame | None = None,
    day_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete hourly grid preserving missing actual observations as NaN.

    Missing timestamps (165 slots across 2011-2012, including 2 in the 28-day
    test window) are preserved as rows with `is_observed = False` and `cnt = NaN`.
    Only deterministic calendar attributes known in advance (date, hour, year,
    month, weekday, season, holiday, workingday) are populated for missing slots.
    """
    if hour_df is None or day_df is None:
        raw_h, raw_d = load_raw_datasets()
        if hour_df is None:
            hour_df = raw_h
        if day_df is None:
            day_df = raw_d

    df = hour_df.copy()
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)

    full_idx = pd.date_range(
        start=pd.Timestamp("2011-01-01 00:00:00"),
        end=pd.Timestamp("2012-12-31 23:00:00"),
        freq="h",
    )
    grid = pd.DataFrame({"timestamp": full_idx})
    grid["dteday"] = grid["timestamp"].dt.strftime("%Y-%m-%d")
    grid["hr"] = grid["timestamp"].dt.hour.astype(int)
    grid["yr"] = (grid["timestamp"].dt.year - 2011).astype(int)
    grid["mnth"] = grid["timestamp"].dt.month.astype(int)
    # UCI weekday convention: 0=Sunday, 1=Monday, ..., 6=Saturday
    grid["weekday"] = ((grid["timestamp"].dt.dayofweek + 1) % 7).astype(int)

    # Calendar schedule from day.csv contains only pre-known calendar attributes
    # (season & official D.C. holiday schedule); no weather or target columns used.
    cal_schedule = day_df[["dteday", "season", "holiday", "workingday"]].drop_duplicates("dteday")
    grid = grid.merge(cal_schedule, on="dteday", how="left")

    # Merge observed hourly values onto canonical grid
    obs_cols = [
        "timestamp",
        "instant",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "casual",
        "registered",
        "cnt",
    ]
    merged = grid.merge(df[obs_cols], on="timestamp", how="left")
    merged["is_observed"] = merged["cnt"].notna()

    # Derived deterministic calendar flags (safe at forecast time)
    merged["is_weekend"] = merged["weekday"].isin([0, 6]).astype(int)
    merged["date"] = merged["timestamp"].dt.normalize()

    return merged


def get_split_dates(cfg: Dict | None = None) -> Dict[str, pd.Timestamp]:
    """Return chronological split boundary timestamps."""
    if cfg is None:
        cfg = load_config()
    s = cfg["splits"]
    return {
        "train_start": pd.Timestamp(s["train_start"]),
        "train_end": pd.Timestamp(s["train_end"]),
        "val_start": pd.Timestamp(s["val_start"]),
        "val_end": pd.Timestamp(s["val_end"]),
        "test_start": pd.Timestamp(s["test_start"]),
        "test_end": pd.Timestamp(s["test_end"]),
    }


def get_validation_dates(cfg: Dict | None = None) -> list[pd.Timestamp]:
    """Return ordered list of 28 validation dates."""
    b = get_split_dates(cfg)
    return list(pd.date_range(b["val_start"], b["val_end"], freq="D"))


def get_test_dates(cfg: Dict | None = None) -> list[pd.Timestamp]:
    """Return ordered list of 28 held-out test dates."""
    b = get_split_dates(cfg)
    return list(pd.date_range(b["test_start"], b["test_end"], freq="D"))
