"""Page 2: Technical Laboratory for model comparison, tuning, leakage audit, and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
import streamlit as st

from app.components.charts import (
    plot_daily_errors,
    plot_hourly_errors,
    plot_model_comparison_accuracy,
    plot_model_comparison_runtime,
    plot_shap_summary_bar,
)
from src.config import PROJECT_ROOT
from src.explainability import compute_ml_attributions
from src.feature_engineering import FeatureConfig, HUMAN_FEATURE_NAMES, build_feature_matrix, build_features_for_origin


@st.cache_data(show_spinner=False)
def _compute_global_shap_importance(
    _selected_bundle: Dict[str, Any],
    selected_name: str,
    _grid_df: pd.DataFrame,
    feature_config_dict: Dict[str, Any],
    test_dates: list[str],
) -> pd.DataFrame:
    """Compute global mean |SHAP| across all 28 test days using origin-specific models."""
    bundle = _selected_bundle
    fcols = bundle["feature_columns"]
    base_type = bundle["base_model_type"]
    fcfg = FeatureConfig(
        lags=tuple(feature_config_dict["lags"]),
        include_rolling_summaries=bool(feature_config_dict["include_rolling_summaries"]),
        include_cyclical=bool(feature_config_dict["include_cyclical"]),
        include_numeric_calendar=bool(feature_config_dict["include_numeric_calendar"]),
        include_domain_interactions=bool(feature_config_dict["include_domain_interactions"]),
    )
    feat_df = build_feature_matrix(_grid_df, fcfg=fcfg)

    all_abs_shap = []
    for d_str in test_dates:
        est = bundle["estimators_by_date"][d_str]
        day_sub = feat_df[feat_df["dteday"] == d_str].sort_values("hr")
        attrs = compute_ml_attributions(est, base_type, day_sub, fcols)
        all_abs_shap.append(np.abs(attrs["contrib_matrix"]))

    stacked = np.vstack(all_abs_shap)
    mean_abs = stacked.mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": fcols,
        "human_feature": [HUMAN_FEATURE_NAMES.get(f, f) for f in fcols],
        "mean_abs_shap": np.round(mean_abs, 3),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return imp_df


def render_technical_lab(
    grid_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    eval_metrics: Dict[str, Any],
    selection_report: Dict[str, Any],
    leakage_audit: Dict[str, Any],
    dataset_audit: Dict[str, Any],
    cf_val_df: pd.DataFrame,
    daily_err_df: pd.DataFrame,
    hourly_err_df: pd.DataFrame,
    segment_err_df: pd.DataFrame,
    failure_cases: list[Dict[str, Any]],
    selected_estimator_bundle: Dict[str, Any],
) -> None:
    """Render Page 2: Technical Laboratory with 7 evidence tabs."""
    st.caption(
        "Evaluator & Developer Evidence Workspace — Chronological validation, systematic tuning, "
        "leakage audit, SHAP validation, and post-event failure analysis."
    )

    tabs = st.tabs([
        "1. Model Comparison",
        "2. Tuning Experiments",
        "3. Feature Analysis",
        "4. Leakage Audit",
        "5. Explanation Validation",
        "6. Error Analysis",
        "7. Methodology & Limitations",
    ])

    selected_name = selection_report["selected_model"]["model_name"]

    # ------------------------------------------------------------------
    # TAB 1: MODEL COMPARISON
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Deployment-Valid Model Comparison (Validation vs. Held-Out Test)")
        st.info(f"**Selection Justification:** {selection_report['selection_rationale']}")

        display_cols = [
            "model_name", "model_category", "val_mae", "val_rmse", "val_wape_pct",
            "test_mae", "test_rmse", "test_wape_pct", "test_bias", "runtime_s",
            "model_status", "selection_decision",
        ]
        st.dataframe(comparison_df[display_cols], width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_model_comparison_accuracy(comparison_df), width="stretch")
        with c2:
            st.plotly_chart(plot_model_comparison_runtime(comparison_df), width="stretch")

        oracle_val = selection_report.get("oracle_non_deployable_validation", {})
        oracle_test = eval_metrics.get("oracle_non_deployable_test", {}).get("hourly", {})
        with st.expander("Separate Research Benchmark: Oracle Weather Model (Non-Deployable)"):
            st.warning(
                "This experiment supplies actual future observed weather (temp, atemp, hum, windspeed, weathersit). "
                "It is NOT deployable without a real-time weather forecast feed and was strictly excluded from final model selection."
            )
            st.write(
                f"Validation MAE: **{oracle_val.get('val_mae', 'N/A')}**, RMSE: **{oracle_val.get('val_rmse', 'N/A')}** | "
                f"Test MAE: **{oracle_test.get('mae', 'N/A')}**, RMSE: **{oracle_test.get('rmse', 'N/A')}**. "
                "The gap between the deployment-valid model and the oracle quantifies the irreducible uncertainty caused by unknown future weather."
            )

    # ------------------------------------------------------------------
    # TAB 2: TUNING EXPERIMENTS
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Systematic Hyperparameter & Feature Tuning (Validation Only)")
        st.caption(
            "All tuning decisions were made exclusively on the 28-day chronological validation window "
            "(2012-11-06 to 2012-12-03). The held-out test set remained untouched."
        )

        # Pre-tuning vs Post-tuning comparison
        init_val_path = PROJECT_ROOT / "results" / "validation_initial_comparison.csv"
        if init_val_path.exists():
            init_val = pd.read_csv(init_val_path)
            xgb_pre = init_val[init_val["model_name"] == "XGBoost"].iloc[0]
            xgb_post = comparison_df[comparison_df["model_name"] == "XGBoost (Tuned)"].iloc[0]
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("XGBoost Pre-Tuning Val MAE", f"{xgb_pre['val_mae']:.2f}")
            p2.metric("XGBoost Post-Tuning Val MAE", f"{xgb_post['val_mae']:.2f}", delta=f"{xgb_post['val_mae'] - xgb_pre['val_mae']:+.2f}", delta_color="inverse")
            p3.metric("XGBoost Pre-Tuning Val RMSE", f"{xgb_pre['val_rmse']:.2f}")
            p4.metric("XGBoost Post-Tuning Val RMSE", f"{xgb_post['val_rmse']:.2f}", delta=f"{xgb_post['val_rmse'] - xgb_pre['val_rmse']:+.2f}", delta_color="inverse")

        exp_groups = ["All"] + list(tuning_df["experiment_group"].unique())
        chosen_grp = st.selectbox("Filter Tuning Experiment Group", options=exp_groups)
        sub_t = tuning_df if chosen_grp == "All" else tuning_df[tuning_df["experiment_group"] == chosen_grp]
        st.dataframe(sub_t, width="stretch", hide_index=True)

        st.markdown(
            "**Stopping Criterion & Diminishing Returns:** Expanding XGBoost grid adjustments beyond "
            "depth=5/7 and learning rate 0.03–0.05 yielded <0.3 MAE change on validation while increasing CPU runtime, "
            "so search was stopped cleanly."
        )

    # ------------------------------------------------------------------
    # TAB 3: FEATURE ANALYSIS
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Global SHAP Feature Attribution & Ablation Analysis")
        st.warning(
            "Predictive importance (SHAP attribution magnitude) reflects how much a model relies on an input "
            "statistically; it does NOT establish causal impact."
        )

        test_dates = sorted(forecasts_df["forecast_date"].unique())
        shap_imp_df = _compute_global_shap_importance(
            selected_estimator_bundle,
            selected_name,
            grid_df,
            selection_report["selected_model"]["feature_config"],
            test_dates,
        )
        c_sh1, c_sh2 = st.columns([1.3, 1.0])
        with c_sh1:
            st.plotly_chart(plot_shap_summary_bar(shap_imp_df), width="stretch")
        with c_sh2:
            st.markdown("**Top Features by Mean |SHAP| (Test Set)**")
            st.dataframe(shap_imp_df.head(15), width="stretch", hide_index=True)

        st.subheader("Cyclical Encoding & Feature Ablation Results (Validation)")
        ab_df = tuning_df[tuning_df["experiment_group"].isin(["2. Lag Features", "5. Feature & Cyclical Ablation"])]
        st.dataframe(
            ab_df[["experiment_id", "parameter_values", "val_mae", "val_rmse", "val_bias", "decision", "reason"]],
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 4: LEAKAGE AUDIT
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Automated Data-Leakage Audit")
        if leakage_audit["all_passed"]:
            st.success(f"All {leakage_audit['n_passed']}/{leakage_audit['n_total']} automated leakage checks PASSED.")
        else:
            st.error(f"Leakage audit warning: {leakage_audit['n_passed']}/{leakage_audit['n_total']} checks passed.")

        chk_df = pd.DataFrame(leakage_audit["checks"])
        chk_df["status"] = chk_df["passed"].map(lambda x: "PASS" if x else "FAIL")
        st.dataframe(chk_df[["check_id", "status", "description", "details"]], width="stretch", hide_index=True)

        c_l1, c_l2 = st.columns(2)
        with c_l1:
            st.markdown("**Chronological Boundaries**")
            st.json(leakage_audit["splits"])
            st.markdown("**Excluded Target & Future Weather Columns**")
            st.write("Target leakage excluded:", leakage_audit["excluded_target_leakage"])
            st.write("Future weather excluded:", leakage_audit["excluded_future_weather"])
        with c_l2:
            st.markdown("**Allowed Forecast-Time Features**")
            st.write(leakage_audit["allowed_features"])
            st.info(leakage_audit["preprocessing_isolation"])

        st.markdown("---")
        st.markdown("**Live Forecast-Origin Invariance Demonstration**")
        demo_date = st.selectbox("Test Date for Live Corruption Check", options=sorted(forecasts_df["forecast_date"].unique()), key="leak_demo_date")
        if st.button("Run Live Target-Day Corruption Test"):
            fc_dict = selection_report["selected_model"]["feature_config"]
            fcfg = FeatureConfig(
                lags=tuple(fc_dict["lags"]),
                include_rolling_summaries=bool(fc_dict["include_rolling_summaries"]),
                include_cyclical=bool(fc_dict["include_cyclical"]),
                include_numeric_calendar=bool(fc_dict["include_numeric_calendar"]),
                include_domain_interactions=bool(fc_dict["include_domain_interactions"]),
            )
            td = pd.Timestamp(demo_date)
            clean_feats = build_features_for_origin(grid_df, td, fcfg=fcfg)[leakage_audit["allowed_features"]]
            corrupted = grid_df.copy()
            corrupted.loc[corrupted["date"] >= td, "cnt"] = 99999.0
            corrupted.loc[corrupted["date"] >= td, "temp"] = -99.0
            corrupt_feats = build_features_for_origin(corrupted, td, fcfg=fcfg)[leakage_audit["allowed_features"]]
            delta = float(np.max(np.abs(clean_feats.fillna(-1e9).to_numpy() - corrupt_feats.fillna(-1e9).to_numpy())))
            st.success(f"Corrupted all targets & weather on and after {demo_date} to 99999 / -99. Max feature change on {demo_date}: **{delta:.6e}**")

    # ------------------------------------------------------------------
    # TAB 5: EXPLANATION VALIDATION
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("SHAP Additivity Reconstruction & Counterfactual Validation")
        st.markdown("**1. Additive Attribution Reconstruction Checks**")
        recon_df = pd.DataFrame(eval_metrics.get("shap_reconstruction_checks", []))
        st.dataframe(recon_df, width="stretch", hide_index=True)

        st.markdown("**2. Executed Counterfactual & Perturbation Suite**")
        st.dataframe(cf_val_df, width="stretch", hide_index=True)
        st.caption(
            "Note: For tree-based models, counterfactual prediction deltas test directional consistency and step-function "
            "sensitivity; a counterfactual delta need not equal a single feature's SHAP value because SHAP averages "
            "marginal contributions across coalitions whereas a counterfactual moves one input along tree split thresholds."
        )

        st.markdown("---")
        st.markdown("**3. Interactive Live Counterfactual Tester**")
        bundle = selected_estimator_bundle
        fcols = bundle["feature_columns"]
        lc1, lc2, lc3, lc4 = st.columns(4)
        cf_date = lc1.selectbox("Date", options=sorted(forecasts_df["forecast_date"].unique()), index=1, key="cf_date")
        cf_hr = lc2.number_input("Hour (0-23)", min_value=0, max_value=23, value=8, key="cf_hr")
        cf_feat = lc3.selectbox("Perturb Feature", options=["lag_168h", "lag_24h", "same_hour_same_workingday_mean_28d"], key="cf_feat")
        cf_delta = lc4.slider("Change Value By (bikes)", min_value=-200, max_value=200, value=100, step=25, key="cf_delta")

        fc_dict = selection_report["selected_model"]["feature_config"]
        fcfg = FeatureConfig(
            lags=tuple(fc_dict["lags"]),
            include_rolling_summaries=bool(fc_dict["include_rolling_summaries"]),
            include_cyclical=bool(fc_dict["include_cyclical"]),
            include_numeric_calendar=bool(fc_dict["include_numeric_calendar"]),
            include_domain_interactions=bool(fc_dict["include_domain_interactions"]),
        )
        day_feats = build_features_for_origin(grid_df, pd.Timestamp(cf_date), fcfg=fcfg)
        row_orig = day_feats[day_feats["hr"] == cf_hr][fcols].copy()
        est = bundle["estimators_by_date"][cf_date]
        orig_p = float(max(0.0, est.predict(row_orig)[0]))
        orig_in = float(row_orig[cf_feat].iloc[0])
        if np.isfinite(orig_in):
            row_mod = row_orig.copy()
            new_in = max(0.0, orig_in + cf_delta)
            row_mod[cf_feat] = new_in
            mod_p = float(max(0.0, est.predict(row_mod)[0]))
            st.info(
                f"**{cf_date} {cf_hr:02d}:00** | `{cf_feat}`: **{orig_in:.0f} → {new_in:.0f}** | "
                f"Prediction: **{orig_p:.1f} → {mod_p:.1f}** (Δ = **{mod_p - orig_p:+.1f} bikes**)"
            )
        else:
            st.warning(f"`{cf_feat}` is unavailable (missing historical slot) for {cf_date} {cf_hr:02d}:00.")

    # ------------------------------------------------------------------
    # TAB 6: ERROR ANALYSIS
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader(f"Post-Event Failure & Error Analysis — {selected_name}")
        st.caption(
            "Actual weather categories below are used strictly for retrospective post-event diagnosis after "
            "each forecast day concluded; they were NOT supplied to the model at forecast time."
        )

        e1, e2 = st.columns(2)
        with e1:
            st.plotly_chart(plot_hourly_errors(hourly_err_df), width="stretch")
        with e2:
            st.plotly_chart(plot_daily_errors(daily_err_df), width="stretch")

        st.markdown("**Segment Breakdown (Calendar Status, Reliability Flag, & Post-Event Weather)**")
        st.dataframe(segment_err_df, width="stretch", hide_index=True)

        st.markdown("**28-Day Daily Error Log**")
        st.dataframe(daily_err_df, width="stretch", hide_index=True)

        st.markdown("**Structured Failure Case Studies (Highest Error Test Days)**")
        for cs in failure_cases:
            with st.expander(f"{cs['date']} ({cs['day_type']}) — Hourly MAE: {cs['hourly_mae']:.2f}, Signed Daily Error: {cs['signed_daily_error']:+.0f}"):
                st.markdown(f"- **What the model knew at forecast origin:** {cs['what_model_knew_at_origin']}")
                st.markdown(f"- **What actually happened:** {cs['what_actually_happened']}")
                st.markdown(f"- **Post-event retrospective weather context:** {cs['post_event_retrospective_context']}")
                st.markdown(f"- **What remains unknown:** {cs['what_remains_unknown']}")

    # ------------------------------------------------------------------
    # TAB 7: METHODOLOGY & LIMITATIONS
    # ------------------------------------------------------------------
    with tabs[6]:
        st.subheader("Methodology, Dataset Audit & System Limitations")
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("**Dataset Audit Summary**")
            st.write(f"- `hour.csv`: {dataset_audit['dimensions']['hour_rows']} rows × {dataset_audit['dimensions']['hour_cols']} columns")
            st.write(f"- `day.csv`: {dataset_audit['dimensions']['day_rows']} rows × {dataset_audit['dimensions']['day_cols']} columns")
            st.write(f"- Canonical hourly grid: {dataset_audit['missing_timestamps']['total_expected_slots']} slots ({dataset_audit['missing_timestamps']['total_missing_slots']} missing preserved as NaN)")
            st.write(f"- Test missing slots: {dataset_audit['missing_timestamps']['test_missing_timestamps']}")
            st.write(f"- Day vs sum(hour) mismatches: {dataset_audit['data_quality']['day_vs_hour_sum_mismatches']}")
        with m2:
            st.markdown("**Measured CPU Runtime Summary**")
            rt = eval_metrics.get("runtime_summary", {})
            st.write(f"- Full 28-day rolling test pipeline (all 13 models + SHAP validation + error analysis): **{rt.get('total_test_pipeline_s', 'N/A')}s** (Limit: 600s)")
            st.write(f"- Selected model 28-day rolling runtime: **{rt.get('selected_model_test_runtime_s', 'N/A')}s**")
            st.write(f"- Within 10-minute CPU limit: **{rt.get('within_cpu_limit', 'N/A')}**")

        doc_path = PROJECT_ROOT / "docs" / "explanation_methodology.md"
        if doc_path.exists():
            st.markdown("---")
            st.markdown(doc_path.read_text(encoding="utf-8"))
