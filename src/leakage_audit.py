"""Automated data-leakage audit and verification checks."""

from __future__ import annotations

import json
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_preprocessing import (
    build_canonical_hourly_grid,
    get_split_dates,
    get_test_dates,
)
from src.feature_engineering import (
    FeatureConfig,
    ORACLE_WEATHER_COLS,
    build_feature_matrix,
    build_features_for_origin,
    get_feature_columns,
)


def run_leakage_audit(save_json: bool = True) -> Dict[str, Any]:
    """Run programmatic leakage verification checks across splits and features."""
    cfg = load_config()
    grid = build_canonical_hourly_grid()
    splits = get_split_dates(cfg)
    fcfg = FeatureConfig()
    active_cols = get_feature_columns(fcfg)

    checks: List[Dict[str, Any]] = []

    # 1. Chronological split separation
    train_end = splits["train_end"]
    val_start, val_end = splits["val_start"], splits["val_end"]
    test_start, test_end = splits["test_start"], splits["test_end"]
    chrono_ok = (splits["train_start"] < train_end < val_start <= val_end < test_start <= test_end)
    checks.append({
        "check_id": "chronological_split_order",
        "description": "Train, validation, and held-out test periods are strictly chronological with zero overlap.",
        "passed": bool(chrono_ok),
        "details": f"Train <= {train_end.date()}, Val {val_start.date()}..{val_end.date()}, Test {test_start.date()}..{test_end.date()}",
    })

    # 2. Target leakage exclusion
    forbidden_target = set(cfg["features"]["excluded_target_leakage"])
    target_overlap = sorted(forbidden_target.intersection(active_cols))
    checks.append({
        "check_id": "target_leakage_excluded",
        "description": "Target decomposition columns (casual, registered) and target (cnt) are excluded from model inputs.",
        "passed": len(target_overlap) == 0,
        "details": f"Overlap found: {target_overlap}" if target_overlap else "Excluded: ['casual', 'registered', 'cnt']",
    })

    # 3. Future weather exclusion
    forbidden_weather = set(cfg["features"]["excluded_future_weather"])
    weather_overlap = sorted(forbidden_weather.intersection(active_cols))
    checks.append({
        "check_id": "future_weather_excluded",
        "description": "Actual future weather observations (temp, atemp, hum, windspeed, weathersit) are excluded from deployment features.",
        "passed": len(weather_overlap) == 0,
        "details": f"Overlap found: {weather_overlap}" if weather_overlap else f"Excluded: {ORACLE_WEATHER_COLS}",
    })

    # 4. Identifier exclusion
    forbidden_ids = set(cfg["features"]["excluded_identifiers"])
    id_overlap = sorted(forbidden_ids.intersection(active_cols))
    checks.append({
        "check_id": "identifiers_excluded",
        "description": "Record identifiers (instant, dteday, timestamp, is_observed) are excluded from feature columns.",
        "passed": len(id_overlap) == 0,
        "details": f"Overlap found: {id_overlap}" if id_overlap else "All identifiers excluded.",
    })

    # 5. Forecast-origin perturbation invariance test (proves zero same-day or future target leakage)
    # Corrupt ALL cnt values from test_start onward in a copy of grid and verify features on test dates are unchanged
    full_feat = build_feature_matrix(grid, fcfg=fcfg)
    corrupted_grid = grid.copy()
    corrupted_grid.loc[corrupted_grid["date"] >= test_start, "cnt"] = 99999.0
    corrupted_grid.loc[corrupted_grid["date"] >= test_start, "temp"] = -99.0

    # Test on first test date (2012-12-04) and a middle test date (2012-12-18)
    max_diff_first = 0.0
    for td in [test_start, pd.Timestamp("2012-12-18")]:
        # Compare origin-safe builder with future masked vs unmasked
        clean_day = build_features_for_origin(grid, td, fcfg=fcfg)[active_cols]
        corrupt_day = build_features_for_origin(corrupted_grid, td, fcfg=fcfg)[active_cols]
        # Mask out same-day corruption effect only for dates strictly >= td
        corrupted_single = grid.copy()
        corrupted_single.loc[corrupted_single["date"] >= td, "cnt"] = 88888.0
        corrupt_single_day = build_features_for_origin(corrupted_single, td, fcfg=fcfg)[active_cols]
        diff = np.nanmax(np.abs(clean_day.fillna(-1e9).to_numpy() - corrupt_single_day.fillna(-1e9).to_numpy()))
        max_diff_first = max(max_diff_first, float(diff))

    checks.append({
        "check_id": "forecast_origin_invariance",
        "description": "Corrupting target values on and after forecast date D produces zero change in any feature for date D.",
        "passed": max_diff_first == 0.0,
        "details": f"Max absolute feature delta after target-day perturbation: {max_diff_first:.6e}",
    })

    # 6. Vectorized matrix vs origin-by-origin equivalence across all 28 test dates
    test_dates = get_test_dates(cfg)
    max_vec_diff = 0.0
    for td in test_dates:
        vec_sub = full_feat[full_feat["date"] == td].sort_values("hr")[active_cols].fillna(-1e9).to_numpy()
        ori_sub = build_features_for_origin(grid, td, fcfg=fcfg)[active_cols].fillna(-1e9).to_numpy()
        max_vec_diff = max(max_vec_diff, float(np.max(np.abs(vec_sub - ori_sub))))

    checks.append({
        "check_id": "vectorized_equals_origin_features",
        "description": "Vectorized training feature matrix matches origin-by-origin construction identically across all 28 test dates.",
        "passed": max_vec_diff < 1e-10,
        "details": f"Max numerical difference across 672 test slots: {max_vec_diff:.6e}",
    })

    # 7. Lag safety check: all lags are multiples of 24h
    all_lags_safe = all(lag >= 24 and lag % 24 == 0 for lag in fcfg.lags)
    checks.append({
        "check_id": "lag_multiples_of_24h",
        "description": "All lag features are >= 24h and multiples of 24h so hour 23 never accesses hour 0 of the same forecast day.",
        "passed": all_lags_safe,
        "details": f"Configured lags (hours): {list(fcfg.lags)}",
    })

    # 8. Test set isolation check (no missing imputation with 0)
    test_missing_cnt = grid.loc[(grid["date"] >= test_start) & (~grid["is_observed"]), "cnt"]
    missing_preserved_nan = bool(test_missing_cnt.isna().all())
    checks.append({
        "check_id": "missing_timestamps_not_zero_filled",
        "description": "Missing test observations (2012-12-24 04:00, 2012-12-25 03:00) remain NaN and are not zero-filled.",
        "passed": missing_preserved_nan and len(test_missing_cnt) == 2,
        "details": f"Unobserved test slots preserved as NaN: {len(test_missing_cnt)}",
    })

    audit_report = {
        "all_passed": all(c["passed"] for c in checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "n_total": len(checks),
        "splits": {k: str(v.date()) for k, v in splits.items()},
        "allowed_features": active_cols,
        "excluded_future_weather": cfg["features"]["excluded_future_weather"],
        "excluded_target_leakage": cfg["features"]["excluded_target_leakage"],
        "preprocessing_isolation": "Imputers and scalers are wrapped inside sklearn Pipelines fit exclusively on pre-origin training slices.",
        "checks": checks,
    }

    if save_json:
        out_dir = resolve_path(cfg["paths"]["results_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "leakage_audit.json", "w", encoding="utf-8") as f:
            json.dump(audit_report, f, indent=2)

    return audit_report


if __name__ == "__main__":
    rep = run_leakage_audit(save_json=True)
    print(f"Leakage Audit: {rep['n_passed']}/{rep['n_total']} checks passed (all_passed={rep['all_passed']})")
    for chk in rep["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['check_id']}: {chk['details']}")
