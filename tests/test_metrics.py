"""Tests for evaluation metrics and missing-observation exclusion."""

import numpy as np
import pandas as pd
from src.evaluation import compute_metrics_array, evaluate_predictions


def test_metrics_exclude_unavailable_actuals():
    df = pd.DataFrame({
        "forecast_date": ["2012-12-24"] * 4,
        "hour": [0, 1, 2, 4],
        "predicted": [10.0, 20.0, 30.0, 999.0],  # hour 4 is missing actual
        "actual": [12.0, 18.0, 30.0, np.nan],
        "is_observed": [True, True, True, False],
    })
    ev = evaluate_predictions(df)
    assert ev["hourly"]["n_valid"] == 3
    assert ev["hourly"]["n_missing_slots"] == 1
    # Errors: |10-12|=2, |20-18|=2, |30-30|=0 -> MAE = 4/3 = 1.3333
    assert abs(ev["hourly"]["mae"] - (4.0 / 3.0)) < 1e-3
    # Daily matched total compares 10+20+30=60 vs 12+18+30=60 -> 0 daily error!
    assert ev["daily"]["mae"] == 0.0
    assert len(ev["daily"]["incomplete_dates"]) == 1
    assert ev["daily"]["incomplete_dates"][0]["observed_hours"] == 3


def test_smape_handles_zero_actual_and_pred():
    m = compute_metrics_array(np.array([0.0, 100.0]), np.array([0.0, 100.0]))
    assert m["smape_pct"] == 0.0
    assert m["mae"] == 0.0
    assert m["bias"] == 0.0
