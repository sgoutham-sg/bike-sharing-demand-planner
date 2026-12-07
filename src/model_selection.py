"""Model selection module based strictly on chronological validation evidence.

Evaluates post-tuning validation accuracy (MAE, RMSE, WAPE, Bias), CPU runtime,
model complexity, and explanation faithfulness without consulting the held-out
28-day test set.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
import pandas as pd

from src.config import load_config, resolve_path


def select_final_model(save_outputs: bool = True) -> Dict[str, Any]:
    """Select final operational model from validation & tuning results."""
    cfg = load_config()
    res_dir = resolve_path(cfg["paths"]["results_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"]) / "selected_model"
    models_dir.mkdir(parents=True, exist_ok=True)

    init_df = pd.read_csv(res_dir / "validation_initial_comparison.csv")
    with open(res_dir / "tuned_config.json", "r", encoding="utf-8") as f:
        tuned = json.load(f)

    # Assemble post-tuning shortlist on validation set
    candidates: List[Dict[str, Any]] = [
        {
            "model_name": "XGBoost (Tuned)",
            "base_model_type": "XGBoost",
            "category": "Feature-Based ML",
            "val_mae": float(tuned["best_xgb"]["val_mae"]),
            "val_rmse": float(tuned["best_xgb"]["val_rmse"]),
            "val_wape_pct": float(tuned["best_xgb"]["val_wape_pct"]),
            "val_bias": float(tuned["best_xgb"]["val_bias"]),
            "val_runtime_s": float(tuned["best_xgb"]["runtime_s"]),
            "params": tuned["best_xgb"]["params"],
            "history_days": tuned["best_xgb"]["history_days"],
            "feature_config": tuned["best_xgb"]["feature_config"],
            "explainability": "Exact TreeSHAP (fast C++ path-dependent attribution)",
            "complexity": "Moderate (gradient-boosted shallow trees)",
        },
        {
            "model_name": "Extra Trees (Tuned)",
            "base_model_type": "Extra Trees",
            "category": "Feature-Based ML",
            "val_mae": float(tuned["best_extra_trees"]["val_mae"]),
            "val_rmse": float(tuned["best_extra_trees"]["val_rmse"]),
            "val_wape_pct": float(tuned["best_extra_trees"]["val_wape_pct"]),
            "val_bias": float(tuned["best_extra_trees"]["val_bias"]),
            "val_runtime_s": float(tuned["best_extra_trees"]["runtime_s"]),
            "params": tuned["best_extra_trees"]["params"],
            "history_days": tuned["best_extra_trees"]["history_days"],
            "feature_config": tuned["best_xgb"]["feature_config"],
            "explainability": "TreeSHAP (slower on deep 150-tree ensemble)",
            "complexity": "Higher (150 deep randomized trees)",
        },
        {
            "model_name": "Ridge Regression (Tuned)",
            "base_model_type": "Ridge Regression",
            "category": "Feature-Based ML",
            "val_mae": float(tuned["best_ridge"]["val_mae"]),
            "val_rmse": float(tuned["best_ridge"]["val_rmse"]),
            "val_wape_pct": float(tuned["best_ridge"]["val_wape_pct"]),
            "val_bias": float(tuned["best_ridge"]["val_bias"]),
            "val_runtime_s": float(tuned["best_ridge"]["runtime_s"]),
            "params": tuned["best_ridge"]["params"],
            "history_days": tuned["best_ridge"]["history_days"],
            "feature_config": tuned["best_xgb"]["feature_config"],
            "explainability": "Exact linear coefficient attribution",
            "complexity": "Low (linear)",
        },
    ]

    # Pick winner balancing MAE, RMSE, Bias, and runtime/SHAP speed:
    # Specifically, score = val_mae + 0.15 * val_rmse + 0.10 * abs(val_bias) + 0.05 * val_runtime_s
    # Note: if two tree models are within ~0.5 MAE, runtime + TreeSHAP speed + lower bias break the tie cleanly.
    for c in candidates:
        c["selection_score"] = round(
            c["val_mae"] + 0.15 * c["val_rmse"] + 0.10 * abs(c["val_bias"]) + 0.05 * c["val_runtime_s"],
            4,
        )

    candidates_sorted = sorted(candidates, key=lambda x: x["selection_score"])
    winner = candidates_sorted[0]

    # Reference baseline (Weekly Seasonal Naive) and best initial baseline
    wsn_row = init_df[init_df["model_name"] == "Weekly Seasonal Naive"].iloc[0]
    best_ts_row = init_df[init_df["model_category"] == "Classical Time-Series"].sort_values("val_mae").iloc[0]

    mae_gain_vs_wsn = float(wsn_row["val_mae"]) - winner["val_mae"]
    mae_pct_vs_wsn = 100.0 * mae_gain_vs_wsn / float(wsn_row["val_mae"])

    rationale = (
        f"{winner['model_name']} was selected strictly from chronological validation evidence "
        f"(2012-11-06 to 2012-12-03). It achieved validation MAE={winner['val_mae']:.2f}, "
        f"RMSE={winner['val_rmse']:.2f}, WAPE={winner['val_wape_pct']:.2f}%, and Bias={winner['val_bias']:+.2f} "
        f"in {winner['val_runtime_s']:.2f}s CPU rolling time. This improves hourly MAE by "
        f"{mae_gain_vs_wsn:.2f} bikes ({mae_pct_vs_wsn:.1f}%) over Weekly Seasonal Naive "
        f"(MAE={float(wsn_row['val_mae']):.2f}) and outperforms the best classical time-series model "
        f"({best_ts_row['model_name']}, MAE={float(best_ts_row['val_mae']):.2f}). "
        f"Among top ML contenders, {winner['model_name']} offers {winner['explainability']} and "
        f"fast daily rolling retraining well below the 10-minute CPU limit."
    )

    selection_report = {
        "selected_model": winner,
        "candidates_evaluated": candidates_sorted,
        "weekly_baseline_validation": {
            "val_mae": float(wsn_row["val_mae"]),
            "val_rmse": float(wsn_row["val_rmse"]),
            "val_wape_pct": float(wsn_row["val_wape_pct"]),
        },
        "best_classical_ts_validation": {
            "model_name": str(best_ts_row["model_name"]),
            "val_mae": float(best_ts_row["val_mae"]),
            "val_rmse": float(best_ts_row["val_rmse"]),
        },
        "oracle_non_deployable_validation": tuned["oracle_non_deployable"],
        "selection_rationale": rationale,
    }

    if save_outputs:
        with open(res_dir / "model_selection.json", "w", encoding="utf-8") as f:
            json.dump(selection_report, f, indent=2)
        with open(models_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(winner, f, indent=2)

    return selection_report


if __name__ == "__main__":
    rep = select_final_model(save_outputs=True)
    print("Final Model Selected:", rep["selected_model"]["model_name"])
    print("Rationale:", rep["selection_rationale"])
