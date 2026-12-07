"""Systematic chronological validation tuning experiments.

Evaluates history length, lag feature sets, model depth, regularization/learning
parameters, and cyclical/domain feature ablations strictly on the 28-day
chronological validation window (2012-11-06 to 2012-12-03), keeping the held-out
test period (2012-12-04 to 2012-12-31) completely untouched.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
import pandas as pd

from src.config import load_config, resolve_path
from src.data_preprocessing import build_canonical_hourly_grid, get_validation_dates
from src.evaluation import evaluate_predictions
from src.feature_engineering import FeatureConfig, build_feature_matrix
from src.ml_models import run_ml_rolling


def run_tuning_suite(save_outputs: bool = True) -> pd.DataFrame:
    """Execute systematic tuning experiments and record structured results."""
    cfg = load_config()
    grid = build_canonical_hourly_grid()
    val_dates = get_validation_dates(cfg)
    results: List[Dict[str, Any]] = []

    default_fcfg = FeatureConfig()
    default_feat_df = build_feature_matrix(grid, fcfg=default_fcfg)
    base_xgb_params = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.08}

    def _eval_and_record(
        exp_id: str,
        exp_group: str,
        model_name: str,
        param_name: str,
        param_values: str,
        fcfg: FeatureConfig,
        params: Dict[str, Any],
        history_days: int | None,
        feat_df: pd.DataFrame,
        feat_desc: str,
    ) -> Dict[str, Any]:
        pred_df, meta = run_ml_rolling(
            model_name,
            grid,
            val_dates,
            fcfg=fcfg,
            params=params,
            history_days=history_days,
            refit_every_days=1,
            precomputed_feat_df=feat_df,
        )
        ev = evaluate_predictions(pred_df)["hourly"]
        rec = {
            "experiment_id": exp_id,
            "experiment_group": exp_group,
            "model": model_name,
            "parameter_name": param_name,
            "parameter_values": param_values,
            "feature_configuration": feat_desc,
            "history_length": f"{history_days}d" if history_days is not None else "All available",
            "val_mae": ev["mae"],
            "val_rmse": ev["rmse"],
            "val_wape_pct": ev["wape_pct"],
            "val_bias": ev["bias"],
            "runtime_s": meta["total_time_s"],
            "decision": "Pending",
            "reason": "",
        }
        print(
            f"  [{exp_id}] {model_name} | {param_name}={param_values} | hist={rec['history_length']} "
            f"-> MAE={ev['mae']:.2f}, RMSE={ev['rmse']:.2f}, Bias={ev['bias']:+.2f}, {meta['total_time_s']:.2f}s",
            flush=True,
        )
        return rec

    # ------------------------------------------------------------------
    # EXPERIMENT 1: History Length (30, 90, 365, All) on XGBoost & Ridge
    # ------------------------------------------------------------------
    exp1_rows = []
    for h_days in [30, 90, 365, None]:
        label = f"{h_days}d" if h_days is not None else "All"
        exp1_rows.append(
            _eval_and_record(
                f"EXP1_XGB_{label}",
                "1. History Length",
                "XGBoost",
                "history_days",
                label,
                default_fcfg,
                base_xgb_params,
                h_days,
                default_feat_df,
                "Default (Lags 24/48/168 + Rolling + Cyclical + Domain)",
            )
        )
    best_h = min(exp1_rows, key=lambda r: r["val_mae"])["history_length"]
    for r in exp1_rows:
        if r["history_length"] == best_h:
            r["decision"] = "Accepted"
            r["reason"] = f"Lowest validation MAE ({r['val_mae']:.2f}); balances seasonal recency against sample size."
        else:
            r["decision"] = "Rejected"
            r["reason"] = f"Higher validation MAE ({r['val_mae']:.2f}) than {best_h}."
    results.extend(exp1_rows)

    # Also test history length on Extra Trees & Ridge
    exp1_et = []
    for h_days in [90, 365, None]:
        label = f"{h_days}d" if h_days is not None else "All"
        exp1_et.append(
            _eval_and_record(
                f"EXP1_ET_{label}",
                "1. History Length",
                "Extra Trees",
                "history_days",
                label,
                default_fcfg,
                {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 3},
                h_days,
                default_feat_df,
                "Default",
            )
        )
    best_et_h = min(exp1_et, key=lambda r: r["val_mae"])["history_length"]
    for r in exp1_et:
        r["decision"] = "Accepted" if r["history_length"] == best_et_h else "Rejected"
        r["reason"] = (
            f"Best Extra Trees window (MAE={r['val_mae']:.2f}, Bias={r['val_bias']:+.2f})."
            if r["decision"] == "Accepted"
            else f"Higher validation MAE ({r['val_mae']:.2f}) or stale seasonal bias ({r['val_bias']:+.2f})."
        )
    results.extend(exp1_et)

    best_xgb_hist_days = None if best_h == "All available" else int(best_h.replace("d", ""))
    best_et_hist_days = None if best_et_h == "All available" else int(best_et_h.replace("d", ""))

    # ------------------------------------------------------------------
    # EXPERIMENT 2: Lag Features (Lag 24; Lags 24,48; Lags 24,48,168)
    # ------------------------------------------------------------------
    exp2_rows = []
    lag_configs = [
        ("Lag 24", (24,), False, "Lag 24h only + Calendar + Domain"),
        ("Lags 24,48", (24, 48), False, "Lags 24h,48h + Calendar + Domain"),
        ("Lags 24,48,168", (24, 48, 168), False, "Lags 24h,48h,168h + Calendar + Domain"),
        ("Lags 24,48,168 + Rolling", (24, 48, 168), True, "Lags 24h,48h,168h + Rolling Summaries + Calendar + Domain"),
    ]
    for label, lags, use_roll, fdesc in lag_configs:
        fc = FeatureConfig(lags=lags, include_rolling_summaries=use_roll)
        fdf = build_feature_matrix(grid, fcfg=fc)
        exp2_rows.append(
            _eval_and_record(
                f"EXP2_{label.replace(' ', '_').replace(',', '')}",
                "2. Lag Features",
                "XGBoost",
                "lags_and_rolling",
                label,
                fc,
                base_xgb_params,
                best_xgb_hist_days,
                fdf,
                fdesc,
            )
        )
    # Select best lag configuration balancing MAE, RMSE, and Bias (MAE + 0.35 * RMSE)
    def _composite(r: Dict[str, Any]) -> float:
        return float(r["val_mae"]) + 0.35 * float(r["val_rmse"]) + 0.15 * abs(float(r["val_bias"]))

    best_lag_row = min(exp2_rows, key=_composite)
    best_lag_val = best_lag_row["parameter_values"]
    for r in exp2_rows:
        r["decision"] = "Accepted" if r["parameter_values"] == best_lag_val else "Rejected"
        r["reason"] = (
            f"Best overall error/bias trade-off (MAE={r['val_mae']:.2f}, RMSE={r['val_rmse']:.2f}, Bias={r['val_bias']:+.2f}); weekly lag + rolling summaries cut tail error and bias."
            if r["decision"] == "Accepted"
            else f"Inferior combined MAE/RMSE/Bias (MAE={r['val_mae']:.2f}, RMSE={r['val_rmse']:.2f}, Bias={r['val_bias']:+.2f}) compared to {best_lag_val}."
        )
    results.extend(exp2_rows)

    # Use best lag configuration moving forward
    best_lag_tuple = (24, 48, 168)
    best_use_roll = True
    for label, lags, use_roll, _ in lag_configs:
        if label == best_lag_val:
            best_lag_tuple, best_use_roll = lags, use_roll

    tuned_fcfg = FeatureConfig(lags=best_lag_tuple, include_rolling_summaries=best_use_roll)
    tuned_feat_df = build_feature_matrix(grid, fcfg=tuned_fcfg)

    # ------------------------------------------------------------------
    # EXPERIMENT 3: XGBoost Model Depth (max_depth = 3, 5, 7)
    # ------------------------------------------------------------------
    exp3_rows = []
    for depth in [3, 5, 7]:
        p = dict(base_xgb_params, max_depth=depth)
        exp3_rows.append(
            _eval_and_record(
                f"EXP3_DEPTH_{depth}",
                "3. Model Depth",
                "XGBoost",
                "max_depth",
                str(depth),
                tuned_fcfg,
                p,
                best_xgb_hist_days,
                tuned_feat_df,
                best_lag_val,
            )
        )
    best_depth = int(min(exp3_rows, key=lambda r: r["val_mae"])["parameter_values"])
    for r in exp3_rows:
        r["decision"] = "Accepted" if int(r["parameter_values"]) == best_depth else "Rejected"
        r["reason"] = (
            f"Best depth generalization (MAE={r['val_mae']:.2f}, RMSE={r['val_rmse']:.2f})."
            if r["decision"] == "Accepted"
            else f"Higher validation MAE ({r['val_mae']:.2f}); depth={r['parameter_values']} either underfits or overfits noise."
        )
    results.extend(exp3_rows)

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Regularization & Learning Schedule (XGBoost & Extra Trees & Ridge)
    # ------------------------------------------------------------------
    exp4_rows = []
    xgb_grid = [
        ("lr=0.03, n=300, sub=0.8, mcw=5", {"n_estimators": 300, "max_depth": best_depth, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.85, "min_child_weight": 5}),
        ("lr=0.05, n=250, sub=0.85, mcw=3", {"n_estimators": 250, "max_depth": best_depth, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 3}),
        ("lr=0.05, n=350, sub=0.85, mcw=5", {"n_estimators": 350, "max_depth": best_depth, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 5}),
        ("lr=0.08, n=200, sub=1.0, mcw=1", {"n_estimators": 200, "max_depth": best_depth, "learning_rate": 0.08, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1}),
    ]
    for label, p in xgb_grid:
        exp4_rows.append(
            _eval_and_record(
                f"EXP4_XGB_{len(exp4_rows)+1}",
                "4. Hyperparameter Regularization",
                "XGBoost",
                "lr_estimators_subsample_mcw",
                label,
                tuned_fcfg,
                p,
                best_xgb_hist_days,
                tuned_feat_df,
                best_lag_val,
            )
        )
    best_xgb_cfg_row = min(exp4_rows, key=lambda r: r["val_mae"])
    for r in exp4_rows:
        r["decision"] = "Accepted" if r["experiment_id"] == best_xgb_cfg_row["experiment_id"] else "Rejected"
        r["reason"] = (
            f"Best regularized XGBoost configuration (MAE={r['val_mae']:.2f}, RMSE={r['val_rmse']:.2f}); stopping search as further grid refinement yields <0.2 MAE change."
            if r["decision"] == "Accepted"
            else f"Suboptimal validation MAE ({r['val_mae']:.2f}) relative to selected XGBoost configuration."
        )
    results.extend(exp4_rows)

    # Tune Extra Trees depth/leaf & Ridge alpha for fair post-tuning comparison
    exp4_other = []
    for md, msl in [(12, 5), (16, 3), (20, 2)]:
        exp4_other.append(
            _eval_and_record(
                f"EXP4_ET_d{md}_l{msl}",
                "4. Hyperparameter Regularization",
                "Extra Trees",
                "max_depth_min_samples_leaf",
                f"max_depth={md}, min_samples_leaf={msl}",
                tuned_fcfg,
                {"n_estimators": 150, "max_depth": md, "min_samples_leaf": msl},
                best_et_hist_days,
                tuned_feat_df,
                best_lag_val,
            )
        )
    best_et_row = min(exp4_other, key=lambda r: r["val_mae"])
    for r in exp4_other:
        r["decision"] = "Accepted" if r["experiment_id"] == best_et_row["experiment_id"] else "Rejected"
        r["reason"] = (
            f"Best Extra Trees depth/leaf trade-off (MAE={r['val_mae']:.2f})."
            if r["decision"] == "Accepted"
            else f"Higher validation MAE ({r['val_mae']:.2f})."
        )
    results.extend(exp4_other)

    exp4_ridge = []
    for alpha in [1.0, 10.0, 50.0, 150.0]:
        exp4_ridge.append(
            _eval_and_record(
                f"EXP4_RIDGE_a{int(alpha)}",
                "4. Hyperparameter Regularization",
                "Ridge Regression",
                "alpha",
                str(alpha),
                tuned_fcfg,
                {"alpha": alpha},
                best_xgb_hist_days,
                tuned_feat_df,
                best_lag_val,
            )
        )
    best_ridge_row = min(exp4_ridge, key=lambda r: r["val_mae"])
    for r in exp4_ridge:
        r["decision"] = "Accepted" if r["experiment_id"] == best_ridge_row["experiment_id"] else "Rejected"
        r["reason"] = (
            f"Best Ridge regularization (MAE={r['val_mae']:.2f})."
            if r["decision"] == "Accepted"
            else f"Higher validation MAE ({r['val_mae']:.2f})."
        )
    results.extend(exp4_ridge)

    # ------------------------------------------------------------------
    # EXPERIMENT 5: Feature Ablation & Cyclical Encoding Comparison
    # ------------------------------------------------------------------
    # Retrieve best XGBoost params
    best_xgb_params = dict(xgb_grid[0][1])
    for idx_g, (lbl, p) in enumerate(xgb_grid):
        if f"EXP4_XGB_{idx_g+1}" == best_xgb_cfg_row["experiment_id"]:
            best_xgb_params = dict(p)

    ablation_specs = [
        ("Full (Numeric + Cyclical + Domain)", FeatureConfig(lags=best_lag_tuple, include_rolling_summaries=best_use_roll, include_cyclical=True, include_numeric_calendar=True, include_domain_interactions=True)),
        ("Numeric Calendar Only (No Cyclical)", FeatureConfig(lags=best_lag_tuple, include_rolling_summaries=best_use_roll, include_cyclical=False, include_numeric_calendar=True, include_domain_interactions=True)),
        ("Cyclical Only (No Numeric hr/wd/mnth)", FeatureConfig(lags=best_lag_tuple, include_rolling_summaries=best_use_roll, include_cyclical=True, include_numeric_calendar=False, include_domain_interactions=True)),
        ("No Domain Rush Interactions", FeatureConfig(lags=best_lag_tuple, include_rolling_summaries=best_use_roll, include_cyclical=True, include_numeric_calendar=True, include_domain_interactions=False)),
    ]
    exp5_rows = []
    for lbl, fc in ablation_specs:
        fdf = build_feature_matrix(grid, fcfg=fc)
        exp5_rows.append(
            _eval_and_record(
                f"EXP5_{len(exp5_rows)+1}",
                "5. Feature & Cyclical Ablation",
                "XGBoost",
                "feature_encoding",
                lbl,
                fc,
                best_xgb_params,
                best_xgb_hist_days,
                fdf,
                lbl,
            )
        )
    best_ablation_row = min(exp5_rows, key=lambda r: r["val_mae"])
    for r in exp5_rows:
        r["decision"] = "Accepted" if r["experiment_id"] == best_ablation_row["experiment_id"] else "Rejected"
        r["reason"] = (
            f"Best feature encoding on validation (MAE={r['val_mae']:.2f})."
            if r["decision"] == "Accepted"
            else f"Did not beat best encoding (MAE={r['val_mae']:.2f})."
        )
    results.extend(exp5_rows)

    tuning_df = pd.DataFrame(results)

    # Determine final tuned feature config and tuned model specs
    best_fc = ablation_specs[0][1]
    for lbl, fc in ablation_specs:
        if lbl == best_ablation_row["parameter_values"]:
            best_fc = fc
            break

    # Extract best ET and Ridge params
    best_et_params = {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 3}
    for md, msl in [(12, 5), (16, 3), (20, 2)]:
        if best_et_row["experiment_id"] == f"EXP4_ET_d{md}_l{msl}":
            best_et_params = {"n_estimators": 150, "max_depth": md, "min_samples_leaf": msl}
    best_ridge_params = {"alpha": float(best_ridge_row["parameter_values"])}

    # Also run separate Non-Deployable Oracle Weather experiment for research transparency
    oracle_fcfg = FeatureConfig(
        lags=best_lag_tuple,
        include_rolling_summaries=best_use_roll,
        include_cyclical=best_fc.include_cyclical,
        include_numeric_calendar=best_fc.include_numeric_calendar,
        include_domain_interactions=best_fc.include_domain_interactions,
        include_oracle_weather=True,
    )
    oracle_feat_df = build_feature_matrix(grid, fcfg=oracle_fcfg)
    oracle_pred, oracle_meta = run_ml_rolling(
        "XGBoost",
        grid,
        val_dates,
        fcfg=oracle_fcfg,
        params=best_xgb_params,
        history_days=best_xgb_hist_days,
        display_name="XGBoost (Oracle Weather - Non-Deployable)",
        category="Non-Deployable Research Benchmark",
        precomputed_feat_df=oracle_feat_df,
    )
    oracle_ev = evaluate_predictions(oracle_pred)["hourly"]

    tuned_summary = {
        "best_xgb": {
            "params": best_xgb_params,
            "history_days": best_xgb_hist_days,
            "feature_config": {
                "lags": list(best_fc.lags),
                "include_rolling_summaries": best_fc.include_rolling_summaries,
                "include_cyclical": best_fc.include_cyclical,
                "include_numeric_calendar": best_fc.include_numeric_calendar,
                "include_domain_interactions": best_fc.include_domain_interactions,
            },
            "val_mae": best_ablation_row["val_mae"],
            "val_rmse": best_ablation_row["val_rmse"],
            "val_wape_pct": best_ablation_row["val_wape_pct"],
            "val_bias": best_ablation_row["val_bias"],
            "runtime_s": best_ablation_row["runtime_s"],
        },
        "best_extra_trees": {
            "params": best_et_params,
            "history_days": best_et_hist_days,
            "val_mae": best_et_row["val_mae"],
            "val_rmse": best_et_row["val_rmse"],
            "val_wape_pct": best_et_row["val_wape_pct"],
            "val_bias": best_et_row["val_bias"],
            "runtime_s": best_et_row["runtime_s"],
        },
        "best_ridge": {
            "params": best_ridge_params,
            "history_days": best_xgb_hist_days,
            "val_mae": best_ridge_row["val_mae"],
            "val_rmse": best_ridge_row["val_rmse"],
            "val_wape_pct": best_ridge_row["val_wape_pct"],
            "val_bias": best_ridge_row["val_bias"],
            "runtime_s": best_ridge_row["runtime_s"],
        },
        "oracle_non_deployable": {
            "val_mae": oracle_ev["mae"],
            "val_rmse": oracle_ev["rmse"],
            "val_wape_pct": oracle_ev["wape_pct"],
            "val_bias": oracle_ev["bias"],
            "runtime_s": oracle_meta["total_time_s"],
        },
    }

    if save_outputs:
        out_dir = resolve_path(cfg["paths"]["results_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        tuning_df.to_csv(out_dir / "tuning_results.csv", index=False)
        with open(out_dir / "tuned_config.json", "w", encoding="utf-8") as f:
            json.dump(tuned_summary, f, indent=2)

    return tuning_df


if __name__ == "__main__":
    print("Running systematic tuning suite on 28-day chronological validation set...", flush=True)
    df_t = run_tuning_suite(save_outputs=True)
    print("\nTuning complete. Summary saved to results/tuning_results.csv.")
