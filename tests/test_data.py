"""Tests for dataset loading, canonical grid construction, and missing timestamp handling."""

import pandas as pd
from src.data_audit import run_data_audit
from src.data_preprocessing import (
    build_canonical_hourly_grid,
    get_split_dates,
    get_test_dates,
    get_validation_dates,
    load_raw_datasets,
)


def test_raw_dataset_dimensions_and_columns():
    hour_df, day_df = load_raw_datasets()
    assert hour_df.shape == (17379, 17)
    assert day_df.shape == (731, 16)
    expected_hour_cols = [
        "instant", "dteday", "season", "yr", "mnth", "hr", "holiday",
        "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
        "windspeed", "casual", "registered", "cnt",
    ]
    assert list(hour_df.columns) == expected_hour_cols
    assert (hour_df["cnt"] == hour_df["casual"] + hour_df["registered"]).all()


def test_canonical_grid_and_missing_timestamps():
    grid = build_canonical_hourly_grid()
    assert len(grid) == 731 * 24  # 17,544 hourly slots
    assert int(grid["is_observed"].sum()) == 17379
    assert int((~grid["is_observed"]).sum()) == 165

    # Missing slots must remain NaN, never 0
    missing_rows = grid[~grid["is_observed"]]
    assert missing_rows["cnt"].isna().all()

    # Exact missing timestamps in final 28-day test period
    splits = get_split_dates()
    test_missing = grid[(grid["date"] >= splits["test_start"]) & (~grid["is_observed"])]
    assert len(test_missing) == 2
    assert set(test_missing["timestamp"].dt.strftime("%Y-%m-%d %H:%M")) == {
        "2012-12-24 04:00",
        "2012-12-25 03:00",
    }


def test_chronological_splits_and_28_day_test_range():
    splits = get_split_dates()
    assert splits["train_end"] < splits["val_start"]
    assert splits["val_end"] < splits["test_start"]

    val_dates = get_validation_dates()
    test_dates = get_test_dates()
    assert len(val_dates) == 28
    assert len(test_dates) == 28
    assert test_dates[0] == pd.Timestamp("2012-12-04")
    assert test_dates[-1] == pd.Timestamp("2012-12-31")


def test_data_audit_consistency():
    audit = run_data_audit(save_json=False)
    assert audit["data_quality"]["day_vs_hour_sum_mismatches"] == 0
    assert audit["missing_timestamps"]["test_observed_slots"] == 670
    assert audit["missing_timestamps"]["test_expected_slots"] == 672
