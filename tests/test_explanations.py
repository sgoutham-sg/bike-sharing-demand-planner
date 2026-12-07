"""Tests for model-faithful explanations, peak selection, SHAP checks, and counterfactuals."""

import json
import joblib
import numpy as np
import pandas as pd

from src.baseline_models import WeeklySeasonalNaive
from src.config import estimator_bundle_path, resolve_path
from src.data_preprocessing import build_canonical_hourly_grid
from src.explainability import (
    compute_comparable_day_reference,
    compute_ml_attributions,
    explain_baseline_day,
    explain_ml_day,
)
from src.explanation_validation import run_shap_reconstruction_check
from src.feature_engineering import FeatureConfig, build_feature_matrix
from src.uncertainty import assess_forecast_time_uncertainty


def test_shap_reconstruction_and_model_switch_changes_explanations():
    grid = build_canonical_hourly_grid()
    forecasts = pd.read_csv(resolve_path("results/forecasts.csv"))
    with open(resolve_path("results/model_selection.json"), "r", encoding="utf-8") as f:
        sel = json.load(f)

    selected_name = sel["selected_model"]["model_name"]
    fc_dict = sel["selected_model"]["feature_config"]
    fcfg = FeatureConfig(
        lags=tuple(fc_dict["lags"]),
        include_rolling_summaries=bool(fc_dict["include_rolling_summaries"]),
        include_cyclical=bool(fc_dict["include_cyclical"]),
        include_numeric_calendar=bool(fc_dict["include_numeric_calendar"]),
        include_domain_interactions=bool(fc_dict["include_domain_interactions"]),
    )
    feat_df = build_feature_matrix(grid, fcfg=fcfg)
    bundle = joblib.load(estimator_bundle_path(selected_name))
    traces = joblib.load(resolve_path("models/baseline_models/forecast_traces.joblib"))

    test_date = "2012-12-05"
    est = bundle["estimators_by_date"][test_date]
    fcols = bundle["feature_columns"]
    base_type = bundle["base_model_type"]

    # SHAP reconstruction check
    check = run_shap_reconstruction_check(est, base_type, feat_df, fcols, [test_date, "2012-12-25"])
    assert check["passed"] is True
    assert check["max_reconstruction_error"] < 1e-3

    # Build explanation for Selected Model vs Weekly Seasonal Naive
    comp_ref = compute_comparable_day_reference(grid, pd.Timestamp(test_date))
    unc = assess_forecast_time_uncertainty(grid, pd.Timestamp(test_date))

    sel_day = forecasts[(forecasts["forecast_date"] == test_date) & (forecasts["model_name"] == selected_name)].sort_values("hour")
    day_feats = feat_df[feat_df["dteday"] == test_date].sort_values("hr").reset_index(drop=True)
    attrs = compute_ml_attributions(est, base_type, day_feats, fcols)
    exp_sel = explain_ml_day(sel_day, day_feats, attrs, comp_ref, unc)

    # Top 3 peaks strictly equal largest 3 predicted hours
    expected_top3_hrs = sel_day.nlargest(3, "predicted")["hour"].tolist()
    assert [p["hour"] for p in exp_sel["peak_explanations"]] == expected_top3_hrs

    wsn_day = forecasts[(forecasts["forecast_date"] == test_date) & (forecasts["model_name"] == "Weekly Seasonal Naive")].sort_values("hour").copy()
    wsn_day["trace"] = [traces[("Weekly Seasonal Naive", test_date, int(h))] for h in wsn_day["hour"]]
    exp_wsn = explain_baseline_day(wsn_day, comp_ref, unc)

    # Switching model selector changes predictions, method, and explanation text
    assert not np.allclose(sel_day["predicted"].to_numpy(), wsn_day["predicted"].to_numpy())
    assert exp_sel["method"] != exp_wsn["method"]
    assert exp_sel["day_summary"] != exp_wsn["day_summary"]


def test_weekly_baseline_mathematical_consistency():
    grid = build_canonical_hourly_grid()
    td = pd.Timestamp("2012-12-10")
    hist = grid[grid["date"] < td]
    target = grid[grid["date"] == td].sort_values("hr")
    wn = WeeklySeasonalNaive()
    preds, traces = wn.predict_day(hist, target)

    # Verify each prediction equals exact t - 168h observed value
    obs = hist[hist["is_observed"]].set_index("timestamp")["cnt"]
    for idx, (_, row) in enumerate(target.iterrows()):
        lag_ts = row["timestamp"] - pd.Timedelta(days=7)
        assert abs(preds[idx] - float(obs.loc[lag_ts])) < 1e-6
        assert traces[idx]["reference_timestamp"] == lag_ts.strftime("%Y-%m-%d %H:%M")


def test_counterfactual_reproducibility():
    cf_path = resolve_path("results/explanation_validation.csv")
    assert cf_path.exists()
    cf_df = pd.read_csv(cf_path)
    assert len(cf_df) >= 5
    assert "Supported" in cf_df["validation_outcome"].iloc[-1] or (cf_df["validation_outcome"].str.startswith("Supported")).any()
