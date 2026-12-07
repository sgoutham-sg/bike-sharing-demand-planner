"""End-to-end CLI pipeline runner for Bike-Share Demand Planner."""

from __future__ import annotations

import argparse
import time

from src.data_audit import run_data_audit
from src.leakage_audit import run_leakage_audit
from src.model_selection import select_final_model
from src.rolling_forecast import run_full_test_pipeline
from src.tuning import run_tuning_suite
from src.validation import run_initial_validation_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Bike-Share Demand Planner Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "audit", "leakage", "validate", "tune", "select", "forecast"],
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    args = parser.parse_args()
    t_start = time.perf_counter()

    if args.stage in ("all", "audit"):
        print("\n=== Stage 1: Dataset Audit ===", flush=True)
        audit = run_data_audit(save_json=True)
        print(
            f"Observed hourly rows: {audit['dimensions']['hour_rows']}, "
            f"Missing slots: {audit['missing_timestamps']['total_missing_slots']} "
            f"(Test missing: {audit['missing_timestamps']['test_missing_timestamps']})",
            flush=True,
        )

    if args.stage in ("all", "leakage"):
        print("\n=== Stage 2: Automated Leakage Audit ===", flush=True)
        leak = run_leakage_audit(save_json=True)
        print(f"Leakage checks passed: {leak['n_passed']}/{leak['n_total']}", flush=True)
        if not leak["all_passed"]:
            raise RuntimeError("Leakage audit failed! Aborting pipeline.")

    if args.stage in ("all", "validate"):
        print("\n=== Stage 3: Initial Chronological Validation Benchmark ===", flush=True)
        val_df, _ = run_initial_validation_benchmark(save_outputs=True)
        print(val_df[["model_name", "model_category", "val_mae", "val_rmse", "val_runtime_s"]].to_string(index=False), flush=True)

    if args.stage in ("all", "tune"):
        print("\n=== Stage 4: Systematic Tuning Suite ===", flush=True)
        run_tuning_suite(save_outputs=True)

    if args.stage in ("all", "select"):
        print("\n=== Stage 5: Final Model Selection ===", flush=True)
        sel = select_final_model(save_outputs=True)
        print(f"Selected model: {sel['selected_model']['model_name']}", flush=True)
        print(sel["selection_rationale"], flush=True)

    if args.stage in ("all", "forecast"):
        print("\n=== Stage 6: Rolling 24h Test Forecasts, Explanations & Error Analysis ===", flush=True)
        out = run_full_test_pipeline(save_outputs=True)
        print(out["comparison_df"].to_string(index=False), flush=True)

    total_s = time.perf_counter() - t_start
    print(f"\nPipeline stage '{args.stage}' completed in {total_s:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
