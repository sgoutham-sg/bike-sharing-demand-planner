"""Rolling 24-hour-ahead forecast engine across validation and held-out test periods.

Generates 672 hourly prediction slots (28 days x 24 hours) per model without
accessing future targets or future weather, calibrates split-conformal intervals
strictly on validation residuals, and persists predictions, fitted origin-specific
estimators, and explanation traces for zero-retraining Streamlit serving.
"""

from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import json
import time
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd

from src.baseline_models import get_all_baselines, run_baseline_rolling
from src.config import estimator_bundle_path, load_config, resolve_path
from src.data_preprocessing import (
    build_canonical_hourly_grid,
    get_test_dates,
    get_validation_dates,
)
from src.error_analysis import run_error_analysis
from src.evaluation import evaluate_predictions
from src.explanation_validation import run_counterfactual_validation, run_shap_reconstruction_check
from src.feature_engineering import FeatureConfig, build_feature_matrix, get_feature_columns
from src.ml_models import make_ml_estimator
from src.time_series_models import run_ets_rolling, run_sarima_rolling
from src.uncertainty import apply_conformal_intervals, fit_conformal_calibrator


def _run_ml_rolling_with_models(
    base_model_type: str,
    display_name: str,
    grid_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    target_dates: List[pd.Timestamp],
    fcfg: FeatureConfig,
    params: Dict[str, Any],
    history_days: int | None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run rolling 24h ML forecast and retain per-date origin-trained estimators."""
    feat_cols = get_feature_columns(fcfg)
    records: List[Dict[str, Any]] = []
    estimators_by_date: Dict[str, Any] = {}
    train_time = 0.0
    predict_time = 0.0

    for td in target_dates:
        td_norm = pd.Timestamp(td).normalize()
        d_str = td_norm.strftime("%Y-%m-%d")
        origin = td_norm - pd.Timedelta(hours=1)

        t0 = time.perf_counter()
        train_mask = feat_df["is_observed"] & (feat_df["date"] < td_norm)
        if history_days is not None:
            train_mask = train_mask & (feat_df["date"] >= td_norm - pd.Timedelta(days=int(history_days)))
        train_sub = feat_df.loc[train_mask]
        est = make_ml_estimator(base_model_type, params=params)
        est.fit(train_sub[feat_cols], train_sub["cnt"].to_numpy(dtype=float))
        train_time += time.perf_counter() - t0
        estimators_by_date[d_str] = est

        t1 = time.perf_counter()
        day_sub = feat_df[feat_df["date"] == td_norm].sort_values("hr")
        raw_preds = np.asarray(est.predict(day_sub[feat_cols]), dtype=float)
        clipped_preds = np.clip(raw_preds, 0.0, None)
        predict_time += time.perf_counter() - t1

        for idx, (_, row) in enumerate(day_sub.iterrows()):
            actual_val = float(row["cnt"]) if bool(row["is_observed"]) else np.nan
            pred_val = float(clipped_preds[idx])
            records.append({
                "forecast_date": d_str,
                "forecast_origin": origin.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": row["timestamp"],
                "hour": int(row["hr"]),
                "model_name": display_name,
                "model_category": "Feature-Based ML",
                "predicted": pred_val,
                "raw_predicted": float(raw_preds[idx]),
                "actual": actual_val,
                "is_observed": bool(row["is_observed"]),
                "abs_error": abs(pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
                "signed_error": (pred_val - actual_val) if np.isfinite(actual_val) else np.nan,
            })

    meta = {
        "model_name": display_name,
        "base_model_type": base_model_type,
        "train_time_s": round(train_time, 4),
        "predict_time_s": round(predict_time, 4),
        "total_time_s": round(train_time + predict_time, 4),
    }
    return pd.DataFrame(records), meta, estimators_by_date


def run_full_test_pipeline(save_outputs: bool = True) -> Dict[str, Any]:
    """Execute complete rolling evaluation, conformal calibration, explanation checks, and persistence."""
    total_t0 = time.perf_counter()
    cfg = load_config()
    res_dir = resolve_path(cfg["paths"]["results_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    selected_dir = models_dir / "selected_model"
    baseline_dir = models_dir / "baseline_models"
    selected_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)

    t_load0 = time.perf_counter()
    grid = build_canonical_hourly_grid()
    val_dates = get_validation_dates(cfg)
    test_dates = get_test_dates(cfg)
    data_load_s = time.perf_counter() - t_load0

    with open(res_dir / "model_selection.json", "r", encoding="utf-8") as f:
        selection = json.load(f)
    with open(res_dir / "tuned_config.json", "r", encoding="utf-8") as f:
        tuned = json.load(f)

    selected_info = selection["selected_model"]
    selected_name = selected_info["model_name"]
    fc_dict = selected_info["feature_config"]
    fcfg = FeatureConfig(
        lags=tuple(fc_dict["lags"]),
        include_rolling_summaries=bool(fc_dict["include_rolling_summaries"]),
        include_cyclical=bool(fc_dict["include_cyclical"]),
        include_numeric_calendar=bool(fc_dict["include_numeric_calendar"]),
        include_domain_interactions=bool(fc_dict["include_domain_interactions"]),
    )
    feat_df = build_feature_matrix(grid, fcfg=fcfg)
    feat_cols = get_feature_columns(fcfg)

    all_test_dfs: List[pd.DataFrame] = []
    comparison_rows: List[Dict[str, Any]] = []
    eval_details: Dict[str, Any] = {}
    traces_store: Dict[str, Any] = {}
    estimators_store: Dict[str, Dict[str, Any]] = {}
    calibrators_store: Dict[str, Any] = {}

    def _finalize_model(
        m_name: str,
        m_cat: str,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        val_time_s: float,
        test_time_s: float,
        decision: str,
    ) -> None:
        cal = fit_conformal_calibrator(
            val_df.merge(
                grid[["dteday", "workingday"]].drop_duplicates("dteday"),
                left_on="forecast_date",
                right_on="dteday",
                how="left",
            ),
            alpha=float(cfg["forecasting"]["conformal_alpha"]),
        )
        calibrators_store[m_name] = cal
        test_with_pi = apply_conformal_intervals(test_df, cal, grid)

        val_ev = evaluate_predictions(val_df)
        test_ev = evaluate_predictions(test_with_pi)
        eval_details[m_name] = {
            "category": m_cat,
            "validation": val_ev,
            "test": test_ev,
            "val_runtime_s": round(val_time_s, 3),
            "test_runtime_s": round(test_time_s, 3),
        }

        # Store traces separately from CSV if present
        if "trace" in test_with_pi.columns:
            for _, r in test_with_pi.iterrows():
                traces_store[(m_name, r["forecast_date"], int(r["hour"]))] = r["trace"]
            test_with_pi = test_with_pi.drop(columns=["trace"])
        if "ts_components" in test_with_pi.columns:
            for _, r in test_with_pi.iterrows():
                traces_store[(m_name, r["forecast_date"], int(r["hour"]))] = r["ts_components"]
            test_with_pi = test_with_pi.drop(columns=["ts_components"])

        all_test_dfs.append(test_with_pi)
        comparison_rows.append({
            "model_name": m_name,
            "model_category": m_cat,
            "val_mae": val_ev["hourly"]["mae"],
            "val_rmse": val_ev["hourly"]["rmse"],
            "val_wape_pct": val_ev["hourly"]["wape_pct"],
            "val_bias": val_ev["hourly"]["bias"],
            "test_mae": test_ev["hourly"]["mae"],
            "test_rmse": test_ev["hourly"]["rmse"],
            "test_wape_pct": test_ev["hourly"]["wape_pct"],
            "test_bias": test_ev["hourly"]["bias"],
            "test_r2": test_ev["hourly"]["r2"],
            "test_daily_mae": test_ev["daily"]["mae"],
            "test_n_valid": test_ev["hourly"]["n_valid"],
            "pi_coverage_pct": test_ev["prediction_intervals"].get("empirical_coverage_pct", np.nan),
            "runtime_s": round(test_time_s, 3),
            "model_status": "Evaluated (28-day rolling)",
            "selection_decision": decision,
        })
        print(
            f"  [TEST] {m_name:32s} | Val MAE={val_ev['hourly']['mae']:5.2f} | "
            f"Test MAE={test_ev['hourly']['mae']:5.2f} RMSE={test_ev['hourly']['rmse']:5.2f} "
            f"WAPE={test_ev['hourly']['wape_pct']:5.2f}% Bias={test_ev['hourly']['bias']:+5.2f} | {test_time_s:.2f}s",
            flush=True,
        )

    # 1. Category A: All Baselines
    for baseline in get_all_baselines():
        v_df, v_t = run_baseline_rolling(baseline, grid, val_dates)
        t_df, t_t = run_baseline_rolling(baseline, grid, test_dates)
        dec = "Benchmark Baseline" if baseline.name == "Weekly Seasonal Naive" else "Baseline Reference"
        _finalize_model(baseline.name, "Baseline", v_df, t_df, v_t, t_t, dec)

    # 2. Category B: Tuned & Default ML models
    ml_runs = [
        ("XGBoost", "XGBoost (Tuned)", tuned["best_xgb"]["params"], tuned["best_xgb"]["history_days"]),
        ("Extra Trees", "Extra Trees (Tuned)", tuned["best_extra_trees"]["params"], tuned["best_extra_trees"]["history_days"]),
        ("Ridge Regression", "Ridge Regression (Tuned)", tuned["best_ridge"]["params"], tuned["best_ridge"]["history_days"]),
        ("Random Forest", "Random Forest", {"n_estimators": 150, "max_depth": 14, "min_samples_leaf": 3}, 365),
        ("HistGradientBoosting", "HistGradientBoosting", {"max_iter": 200, "max_depth": 6, "learning_rate": 0.08}, 365),
    ]
    for base_type, disp_name, params, hist_days in ml_runs:
        print(f"  Running ML rolling (val + test): {disp_name}...", flush=True)
        v_df, v_meta, _ = _run_ml_rolling_with_models(base_type, disp_name, grid, feat_df, val_dates, fcfg, params, hist_days)
        t_df, t_meta, t_ests = _run_ml_rolling_with_models(base_type, disp_name, grid, feat_df, test_dates, fcfg, params, hist_days)
        estimators_store[disp_name] = {
            "base_model_type": base_type,
            "feature_columns": feat_cols,
            "estimators_by_date": t_ests,
        }
        dec = "SELECTED FINAL MODEL" if disp_name == selected_name else "Evaluated ML Alternative"
        _finalize_model(disp_name, "Feature-Based ML", v_df, t_df, v_meta["total_time_s"], t_meta["total_time_s"], dec)

    # 3. Category C: Classical Time-Series Models
    ts_configs = [
        ("ETS (Holt-Winters 168h)", lambda dts: run_ets_rolling(grid, dts, window_days=56, seasonal_periods=168)),
        ("SARIMA (24h Seasonal)", lambda dts: run_sarima_rolling(grid, dts, window_days=28, use_calendar_exog=False, refit_every_days=7)),
        ("SARIMAX (Calendar Exog)", lambda dts: run_sarima_rolling(grid, dts, window_days=28, use_calendar_exog=True, refit_every_days=7)),
    ]
    for ts_name, ts_fn in ts_configs:
        v_df, v_meta = ts_fn(val_dates)
        t_df, t_meta = ts_fn(test_dates)
        _finalize_model(ts_name, "Classical Time-Series", v_df, t_df, v_meta["total_time_s"], t_meta["total_time_s"], "Evaluated Classical TS")

    forecasts_df = pd.concat(all_test_dfs, ignore_index=True)
    comparison_df = pd.DataFrame(comparison_rows).sort_values("val_mae").reset_index(drop=True)

    # Non-deployable Oracle Weather test benchmark (reported strictly separately)
    oracle_fcfg = FeatureConfig(
        lags=fcfg.lags,
        include_rolling_summaries=fcfg.include_rolling_summaries,
        include_cyclical=fcfg.include_cyclical,
        include_numeric_calendar=fcfg.include_numeric_calendar,
        include_domain_interactions=fcfg.include_domain_interactions,
        include_oracle_weather=True,
    )
    oracle_feat_df = build_feature_matrix(grid, fcfg=oracle_fcfg)
    oracle_test_df, oracle_meta, _ = _run_ml_rolling_with_models(
        "XGBoost",
        "XGBoost (Oracle Weather - Non-Deployable)",
        grid,
        oracle_feat_df,
        test_dates,
        oracle_fcfg,
        selected_info["params"],
        selected_info["history_days"],
    )
    oracle_test_ev = evaluate_predictions(oracle_test_df)

    # Run explanation validation (SHAP reconstruction + counterfactuals) on selected model
    t_exp0 = time.perf_counter()
    sel_est_bundle = estimators_store[selected_name]
    sample_test_str = "2012-12-05"
    sel_est_sample = sel_est_bundle["estimators_by_date"][sample_test_str]
    shap_check = run_shap_reconstruction_check(
        sel_est_sample,
        selected_info["base_model_type"],
        feat_df,
        feat_cols,
        ["2012-12-05", "2012-12-08", "2012-12-25"],
    )
    ridge_check = run_shap_reconstruction_check(
        estimators_store["Ridge Regression (Tuned)"]["estimators_by_date"][sample_test_str],
        "Ridge Regression",
        feat_df,
        feat_cols,
        ["2012-12-05"],
    )
    cf_df = run_counterfactual_validation(
        sel_est_sample,
        selected_info["base_model_type"],
        grid,
        feat_df,
        feat_cols,
        test_dates,
        save_csv=save_outputs,
    )
    exp_val_time_s = time.perf_counter() - t_exp0

    # Run post-event error analysis for selected model
    err_analysis = run_error_analysis(forecasts_df, grid, selected_name, save_outputs=save_outputs)

    total_elapsed_s = time.perf_counter() - total_t0

    runtime_summary = {
        "data_load_s": round(data_load_s, 3),
        "total_test_pipeline_s": round(total_elapsed_s, 3),
        "explanation_validation_s": round(exp_val_time_s, 3),
        "selected_model_test_runtime_s": eval_details[selected_name]["test_runtime_s"],
        "cpu_limit_s": 600.0,
        "within_cpu_limit": total_elapsed_s < 600.0,
    }

    if save_outputs:
        forecasts_df.to_csv(res_dir / "forecasts.csv", index=False)
        comparison_df.to_csv(res_dir / "model_comparison.csv", index=False)
        with open(res_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "selected_model": selected_name,
                    "models": eval_details,
                    "oracle_non_deployable_test": oracle_test_ev,
                    "runtime_summary": runtime_summary,
                    "shap_reconstruction_checks": [shap_check, ridge_check],
                },
                f,
                indent=2,
            )
        # Save per-model estimator bundles for fast lazy loading in Streamlit
        for m_name, bundle in estimators_store.items():
            joblib.dump(bundle, estimator_bundle_path(m_name), compress=3)
        joblib.dump(traces_store, baseline_dir / "forecast_traces.joblib", compress=3)
        joblib.dump(calibrators_store, selected_dir / "conformal_calibrators.joblib", compress=3)

    return {
        "forecasts_df": forecasts_df,
        "comparison_df": comparison_df,
        "runtime_summary": runtime_summary,
        "shap_checks": [shap_check, ridge_check],
        "counterfactual_df": cf_df,
        "error_analysis": err_analysis,
    }


if __name__ == "__main__":
    print("Running full rolling 24h test forecast & evaluation pipeline...", flush=True)
    out = run_full_test_pipeline(save_outputs=True)
    print(f"\nCompleted in {out['runtime_summary']['total_test_pipeline_s']:.2f}s (limit: 600s).")
    print("\nModel Comparison (sorted by validation MAE):")
    print(out["comparison_df"].to_string(index=False))
