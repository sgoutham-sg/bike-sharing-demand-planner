"""Tests for automated data-leakage prevention and origin invariance."""

import numpy as np
import pandas as pd
from src.data_preprocessing import build_canonical_hourly_grid, get_split_dates
from src.feature_engineering import FeatureConfig, build_feature_matrix, get_feature_columns
from src.leakage_audit import run_leakage_audit


def test_leakage_audit_passes_all_checks():
    report = run_leakage_audit(save_json=False)
    assert report["all_passed"] is True
    assert report["n_passed"] == report["n_total"]


def test_no_future_lag_or_rolling_leakage_on_test_start():
    grid = build_canonical_hourly_grid()
    splits = get_split_dates()
    test_start = splits["test_start"]
    fcfg = FeatureConfig()
    cols = get_feature_columns(fcfg)

    clean = build_feature_matrix(grid, fcfg=fcfg)
    corrupted = grid.copy()
    corrupted.loc[corrupted["date"] >= test_start, "cnt"] = 50000.0
    corrupted.loc[corrupted["date"] >= test_start, ["temp", "atemp", "hum", "windspeed", "weathersit"]] = -50.0
    dirty = build_feature_matrix(corrupted, fcfg=fcfg)

    c_vals = clean[clean["date"] == test_start].sort_values("hr")[cols].fillna(-1e9).to_numpy()
    d_vals = dirty[dirty["date"] == test_start].sort_values("hr")[cols].fillna(-1e9).to_numpy()
    assert np.max(np.abs(c_vals - d_vals)) == 0.0
