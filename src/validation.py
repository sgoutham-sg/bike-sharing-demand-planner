"""Chronological rolling-origin validation protocol and initial model benchmarking."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple
import pandas as pd

from src.baseline_models import get_all_baselines, run_baseline_rolling
from src.config import load_config, resolve_path
from src.data_preprocessing import build_canonical_hourly_grid, get_validation_dates
from src.evaluation import evaluate_predictions
from src.feature_engineering import FeatureConfig, build_feature_matrix
from src.ml_models import get_default_ml_specs, run_ml_rolling
from src.time_series_models import run_ets_rolling, run_sarima_rolling


def run_initial_validation_benchmark(save_outputs: bool = True) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run all initial (pre-tuning) Category A, B, C models on the 28-day validation window."""
    cfg = load_config()
    grid = build_canonical_hourly_grid()
    val_dates = get_validation_dates(cfg)

    rows: List[Dict[str, Any]] = []
    pred_map: Dict[str, pd.DataFrame] = {}

    # Category A: Simple Baselines
    for baseline in get_all_baselines():
        pred_df, runtime_s = run_baseline_rolling(baseline, grid, val_dates)
        ev = evaluate_predictions(pred_df)
        pred_map[baseline.name] = pred_df
        print(f"  [Baseline] {baseline.name}: MAE={ev['hourly']['mae']:.2f}, RMSE={ev['hourly']['rmse']:.2f}, time={runtime_s:.2f}s", flush=True)
        rows.append({
            "model_name": baseline.name,
            "model_category": "Baseline",
            "val_mae": ev["hourly"]["mae"],
            "val_rmse": ev["hourly"]["rmse"],
            "val_wape_pct": ev["hourly"]["wape_pct"],
            "val_bias": ev["hourly"]["bias"],
            "val_r2": ev["hourly"]["r2"],
            "val_daily_mae": ev["daily"]["mae"],
            "val_n_valid": ev["hourly"]["n_valid"],
            "val_runtime_s": round(runtime_s, 3),
        })

    # Category B: Feature-based ML (default configurations, 365-day history)
    fcfg = FeatureConfig()
    feat_df = build_feature_matrix(grid, fcfg=fcfg)
    for spec in get_default_ml_specs():
        pred_df, meta = run_ml_rolling(
            spec["name"],
            grid,
            val_dates,
            fcfg=fcfg,
            params=spec["params"],
            history_days=cfg["models"]["history_days_default"],
            refit_every_days=1,
            precomputed_feat_df=feat_df,
        )
        ev = evaluate_predictions(pred_df)
        pred_map[spec["name"]] = pred_df
        print(f"  [ML] {spec['name']}: MAE={ev['hourly']['mae']:.2f}, RMSE={ev['hourly']['rmse']:.2f}, time={meta['total_time_s']:.2f}s", flush=True)
        rows.append({
            "model_name": spec["name"],
            "model_category": "Feature-Based ML",
            "val_mae": ev["hourly"]["mae"],
            "val_rmse": ev["hourly"]["rmse"],
            "val_wape_pct": ev["hourly"]["wape_pct"],
            "val_bias": ev["hourly"]["bias"],
            "val_r2": ev["hourly"]["r2"],
            "val_daily_mae": ev["daily"]["mae"],
            "val_n_valid": ev["hourly"]["n_valid"],
            "val_runtime_s": round(meta["total_time_s"], 3),
        })

    # Category C: Classical Time-Series Models
    ts_runs = [
        run_ets_rolling(grid, val_dates, window_days=56, seasonal_periods=168),
        run_sarima_rolling(grid, val_dates, window_days=28, order=(1, 0, 1), seasonal_order=(1, 1, 0, 24), use_calendar_exog=False, refit_every_days=7),
        run_sarima_rolling(grid, val_dates, window_days=28, order=(1, 0, 1), seasonal_order=(1, 1, 0, 24), use_calendar_exog=True, refit_every_days=7),
    ]
    for pred_df, meta in ts_runs:
        ev = evaluate_predictions(pred_df)
        mname = meta["model_name"]
        pred_map[mname] = pred_df
        print(f"  [TS] {mname}: MAE={ev['hourly']['mae']:.2f}, RMSE={ev['hourly']['rmse']:.2f}, time={meta['total_time_s']:.2f}s", flush=True)
        rows.append({
            "model_name": mname,
            "model_category": "Classical Time-Series",
            "val_mae": ev["hourly"]["mae"],
            "val_rmse": ev["hourly"]["rmse"],
            "val_wape_pct": ev["hourly"]["wape_pct"],
            "val_bias": ev["hourly"]["bias"],
            "val_r2": ev["hourly"]["r2"],
            "val_daily_mae": ev["daily"]["mae"],
            "val_n_valid": ev["hourly"]["n_valid"],
            "val_runtime_s": round(meta["total_time_s"], 3),
        })

    summary_df = pd.DataFrame(rows).sort_values("val_mae").reset_index(drop=True)
    if save_outputs:
        out_dir = resolve_path(cfg["paths"]["results_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out_dir / "validation_initial_comparison.csv", index=False)

    return summary_df, pred_map


if __name__ == "__main__":
    t0 = time.perf_counter()
    df_sum, _ = run_initial_validation_benchmark(save_outputs=True)
    elapsed = time.perf_counter() - t0
    print(f"Initial Validation Benchmark completed in {elapsed:.2f}s:")
    print(df_sum.to_string(index=False))
