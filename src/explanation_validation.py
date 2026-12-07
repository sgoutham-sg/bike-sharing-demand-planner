"""Explanation validation module: SHAP reconstruction, counterfactuals, and baseline/TS perturbation checks."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.baseline_models import WeeklySeasonalNaive
from src.config import load_config, resolve_path
from src.explainability import compute_ml_attributions
from src.feature_engineering import FeatureConfig, build_feature_matrix, get_feature_columns
from src.time_series_models import _prepare_contiguous_history, _prepare_future_exog, EXOG_CALENDAR_COLS
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def run_shap_reconstruction_check(
    estimator: Any,
    model_type: str,
    feat_df: pd.DataFrame,
    feature_names: List[str],
    sample_dates: List[str],
) -> Dict[str, Any]:
    """Verify that base_value + sum(attributions) reconstructs raw model predictions."""
    max_err = 0.0
    mean_err = 0.0
    n_checked = 0
    errors: List[float] = []
    method_name = ""

    for d_str in sample_dates:
        day_sub = feat_df[feat_df["dteday"] == d_str].sort_values("hr")
        if len(day_sub) == 0:
            continue
        attr = compute_ml_attributions(estimator, model_type, day_sub, feature_names)
        method_name = attr["method"]
        diffs = np.abs(attr["reconstructed_predictions"] - attr["raw_predictions"])
        errors.extend(diffs.tolist())
        n_checked += len(diffs)

    if errors:
        max_err = float(np.max(errors))
        mean_err = float(np.mean(errors))

    return {
        "model_type": model_type,
        "method": method_name,
        "n_hourly_predictions_checked": n_checked,
        "max_reconstruction_error": round(max_err, 8),
        "mean_reconstruction_error": round(mean_err, 8),
        "passed": max_err < 1e-3,
    }


def run_counterfactual_validation(
    estimator: Any,
    model_type: str,
    grid_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    feature_names: List[str],
    test_dates: List[pd.Timestamp],
    save_csv: bool = True,
) -> pd.DataFrame:
    """Execute genuine counterfactual and perturbation validation tests across models."""
    rows: List[Dict[str, Any]] = []

    # Select representative test dates: a normal working day, a weekend, and Christmas holiday
    candidate_dates = [
        ("2012-12-05", 8, "Working-day morning peak"),
        ("2012-12-05", 17, "Working-day evening peak"),
        ("2012-12-08", 13, "Weekend midday peak"),
        ("2012-12-25", 13, "Holiday midday"),
    ]

    for d_str, target_hr, scenario_label in candidate_dates:
        day_sub = feat_df[feat_df["dteday"] == d_str].sort_values("hr").reset_index(drop=True)
        if len(day_sub) == 0:
            continue
        attr = compute_ml_attributions(estimator, model_type, day_sub, feature_names)
        row_idx = int(day_sub.index[day_sub["hr"] == target_hr][0])
        orig_raw = float(attr["raw_predictions"][row_idx])
        orig_pred = float(max(0.0, orig_raw))
        hr_contribs = attr["contrib_matrix"][row_idx, :]

        # Pick top cited lag/rolling feature and test plausible perturbations
        test_perturbations = [
            ("lag_168h", +100.0, "Increase last week's same-hour demand by +100 bikes"),
            ("lag_24h", -100.0, "Decrease yesterday's same-hour demand by -100 bikes"),
            ("same_hour_same_workingday_mean_28d", +80.0, "Increase comparable 28d same-hour mean by +80 bikes"),
        ]
        for fname, delta, desc in test_perturbations:
            if fname not in feature_names:
                continue
            f_idx = feature_names.index(fname)
            orig_val = float(day_sub.loc[row_idx, fname])
            if not np.isfinite(orig_val):
                continue
            new_val = max(0.0, orig_val + delta)
            actual_delta = new_val - orig_val
            if abs(actual_delta) < 1e-6:
                continue

            mod_row = day_sub.iloc[[row_idx]][feature_names].copy()
            mod_row[fname] = new_val
            mod_pred = float(max(0.0, estimator.predict(mod_row)[0]))
            pred_diff = mod_pred - orig_pred
            shap_val = float(hr_contribs[f_idx])

            expected_dir = "increase" if actual_delta > 0 else "decrease"
            observed_dir = "increase" if pred_diff > 1e-4 else ("decrease" if pred_diff < -1e-4 else "no_change")
            supported = (expected_dir == observed_dir)

            rows.append({
                "model_name": model_type,
                "test_type": "ML Counterfactual Perturbation",
                "scenario": scenario_label,
                "date": d_str,
                "hour": target_hr,
                "feature_perturbed": fname,
                "perturbation": desc,
                "original_input": round(orig_val, 2),
                "modified_input": round(new_val, 2),
                "original_prediction": round(orig_pred, 2),
                "modified_prediction": round(mod_pred, 2),
                "prediction_difference": round(pred_diff, 2),
                "cited_attribution_value": round(shap_val, 2),
                "expected_direction": expected_dir,
                "observed_direction": observed_dir,
                "validation_outcome": "Supported" if supported else "Diverged (tree threshold / flat region)",
            })

        # Calendar counterfactual: flip workingday on 2012-12-05 08:00 (working day -> non-working day)
        if d_str == "2012-12-05" and target_hr == 8 and "workingday" in feature_names:
            mod_row = day_sub.iloc[[row_idx]][feature_names].copy()
            orig_wd = int(mod_row["workingday"].iloc[0])
            mod_row["workingday"] = 0
            if "is_weekend" in mod_row.columns:
                mod_row["is_weekend"] = 1
            if "is_morning_rush" in mod_row.columns:
                mod_row["is_morning_rush"] = 0
            if "is_rush_hour" in mod_row.columns:
                mod_row["is_rush_hour"] = 0
            if "workingday_x_hr" in mod_row.columns:
                mod_row["workingday_x_hr"] = target_hr

            mod_pred = float(max(0.0, estimator.predict(mod_row)[0]))
            pred_diff = mod_pred - orig_pred
            rows.append({
                "model_name": model_type,
                "test_type": "ML Calendar Counterfactual",
                "scenario": scenario_label,
                "date": d_str,
                "hour": target_hr,
                "feature_perturbed": "workingday + rush_hour flags",
                "perturbation": "Switch working day to non-working day at 08:00 AM",
                "original_input": float(orig_wd),
                "modified_input": 0.0,
                "original_prediction": round(orig_pred, 2),
                "modified_prediction": round(mod_pred, 2),
                "prediction_difference": round(pred_diff, 2),
                "cited_attribution_value": round(float(hr_contribs[feature_names.index("workingday")]), 2),
                "expected_direction": "decrease",
                "observed_direction": "decrease" if pred_diff < 0 else "increase",
                "validation_outcome": "Supported" if pred_diff < 0 else "Diverged",
            })

    # Baseline verification: Weekly Seasonal Naive exact formula check
    td_base = pd.Timestamp("2012-12-05")
    hist_base = grid_df[grid_df["date"] < td_base].copy()
    target_base = grid_df[grid_df["date"] == td_base].sort_values("hr")
    wn = WeeklySeasonalNaive()
    orig_base_preds, _ = wn.predict_day(hist_base, target_base)
    orig_8am = float(orig_base_preds[8])

    ref_ts = pd.Timestamp("2012-12-05 08:00:00") - pd.Timedelta(days=7)
    mod_hist = hist_base.copy()
    orig_ref_val = float(mod_hist.loc[mod_hist["timestamp"] == ref_ts, "cnt"].iloc[0])
    mod_hist.loc[mod_hist["timestamp"] == ref_ts, "cnt"] = orig_ref_val + 100.0
    mod_base_preds, _ = wn.predict_day(mod_hist, target_base)
    mod_8am = float(mod_base_preds[8])
    diff_base = mod_8am - orig_8am
    rows.append({
        "model_name": "Weekly Seasonal Naive",
        "test_type": "Baseline Formula Perturbation",
        "scenario": "Working-day morning peak",
        "date": "2012-12-05",
        "hour": 8,
        "feature_perturbed": "cnt(t - 168h)",
        "perturbation": "Increase reference hour one week earlier by +100 bikes",
        "original_input": round(orig_ref_val, 2),
        "modified_input": round(orig_ref_val + 100.0, 2),
        "original_prediction": round(orig_8am, 2),
        "modified_prediction": round(mod_8am, 2),
        "prediction_difference": round(diff_base, 2),
        "cited_attribution_value": 100.0,
        "expected_direction": "increase",
        "observed_direction": "increase" if diff_base > 0 else "no_change",
        "validation_outcome": "Supported (exact +100 match)" if abs(diff_base - 100.0) < 1e-6 else "Diverged",
    })

    # Classical TS perturbation check: ETS (Holt-Winters 168h) historical shock at t - 168h
    hist_ts = _prepare_contiguous_history(hist_base, window_days=56)
    y_orig = hist_ts["cnt"].to_numpy(dtype=float)
    ets_orig = ExponentialSmoothing(
        y_orig, trend="add", damped_trend=True, seasonal="add", seasonal_periods=168, initialization_method="heuristic"
    ).fit(optimized=True, use_brute=False)
    pred_ets_orig = float(max(0.0, ets_orig.forecast(24)[8]))

    y_mod = y_orig.copy()
    # Perturb t - 168h (which is index -168 + 8 = -160 from end of history)
    shock_idx = len(y_mod) - 168 + 8
    orig_ts_in = float(y_mod[shock_idx])
    y_mod[shock_idx] = orig_ts_in + 150.0
    ets_mod = ExponentialSmoothing(
        y_mod, trend="add", damped_trend=True, seasonal="add", seasonal_periods=168, initialization_method="heuristic"
    ).fit(optimized=True, use_brute=False)
    pred_ets_mod = float(max(0.0, ets_mod.forecast(24)[8]))
    diff_ets = pred_ets_mod - pred_ets_orig
    rows.append({
        "model_name": "ETS (Holt-Winters 168h)",
        "test_type": "Classical TS Perturbation",
        "scenario": "Working-day morning peak",
        "date": "2012-12-05",
        "hour": 8,
        "feature_perturbed": "history[t - 168h]",
        "perturbation": "Increase same-hour observation 1 week prior in ETS state buffer by +150 bikes",
        "original_input": round(orig_ts_in, 2),
        "modified_input": round(orig_ts_in + 150.0, 2),
        "original_prediction": round(pred_ets_orig, 2),
        "modified_prediction": round(pred_ets_mod, 2),
        "prediction_difference": round(diff_ets, 2),
        "cited_attribution_value": np.nan,
        "expected_direction": "increase",
        "observed_direction": "increase" if diff_ets > 0 else "decrease",
        "validation_outcome": "Supported" if diff_ets > 0 else "Diverged",
    })

    out_df = pd.DataFrame(rows)
    if save_csv:
        cfg = load_config()
        out_dir = resolve_path(cfg["paths"]["results_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_dir / "explanation_validation.csv", index=False)
    return out_df
