"""Tests for forecast-origin-aware feature engineering."""

import numpy as np
import pandas as pd
from src.data_preprocessing import build_canonical_hourly_grid, get_test_dates
from src.feature_engineering import (
    FeatureConfig,
    ORACLE_WEATHER_COLS,
    build_feature_matrix,
    build_features_for_origin,
    get_feature_columns,
)


def test_feature_columns_exclude_weather_and_targets():
    fcfg = FeatureConfig()
    cols = get_feature_columns(fcfg)
    for w in ORACLE_WEATHER_COLS:
        assert w not in cols
    for t in ["cnt", "casual", "registered", "instant", "dteday", "timestamp"]:
        assert t not in cols


def test_vectorized_matches_origin_builder_exactly():
    grid = build_canonical_hourly_grid()
    fcfg = FeatureConfig()
    cols = get_feature_columns(fcfg)
    vec_df = build_feature_matrix(grid, fcfg=fcfg)

    for td in get_test_dates()[:5]:
        vec_day = vec_df[vec_df["date"] == td].sort_values("hr")[cols].fillna(-1e9).to_numpy()
        ori_day = build_features_for_origin(grid, td, fcfg=fcfg)[cols].fillna(-1e9).to_numpy()
        assert np.allclose(vec_day, ori_day, atol=1e-10)


def test_synthetic_origin_isolation():
    """Verify on a synthetic grid that hour 23 never sees hour 0..22 of the same day."""
    dates = pd.date_range("2012-01-01", "2012-01-20 23:00:00", freq="h")
    syn = pd.DataFrame({
        "timestamp": dates,
        "dteday": dates.strftime("%Y-%m-%d"),
        "date": dates.normalize(),
        "hr": dates.hour,
        "yr": 1,
        "mnth": 1,
        "weekday": ((dates.dayofweek + 1) % 7),
        "season": 1,
        "holiday": 0,
        "workingday": (~dates.dayofweek.isin([5, 6])).astype(int),
        "is_weekend": dates.dayofweek.isin([5, 6]).astype(int),
        "cnt": np.arange(len(dates), dtype=float),
        "is_observed": True,
    })
    target = pd.Timestamp("2012-01-15")
    fcfg = FeatureConfig()
    cols = get_feature_columns(fcfg)

    clean = build_features_for_origin(syn, target, fcfg=fcfg)[cols].to_numpy()
    syn_mod = syn.copy()
    syn_mod.loc[syn_mod["date"] == target, "cnt"] = 999999.0
    perturbed = build_features_for_origin(syn_mod, target, fcfg=fcfg)[cols].to_numpy()
    assert np.allclose(np.nan_to_num(clean, nan=-1.0), np.nan_to_num(perturbed, nan=-1.0), atol=1e-12)
