"""Main Streamlit entrypoint for Bike-Share Demand Planner."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pages.operations import render_operations_dashboard
from app.pages.technical_lab import render_technical_lab
from app.pages.what_if import render_what_if_tab
from src.config import estimator_bundle_path, resolve_path
from src.data_preprocessing import build_canonical_hourly_grid


st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = PROJECT_ROOT / "app" / "styles" / "theme.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading pre-computed forecasts, models, and audit artifacts...")
def load_application_state():
    res_dir = resolve_path("results")
    models_dir = resolve_path("models")

    grid_df = build_canonical_hourly_grid()
    forecasts_df = pd.read_csv(res_dir / "forecasts.csv")
    comparison_df = pd.read_csv(res_dir / "model_comparison.csv")
    tuning_df = pd.read_csv(res_dir / "tuning_results.csv")
    cf_val_df = pd.read_csv(res_dir / "explanation_validation.csv")
    daily_err_df = pd.read_csv(res_dir / "error_analysis.csv")
    hourly_err_df = pd.read_csv(res_dir / "error_analysis_hourly.csv")
    segment_err_df = pd.read_csv(res_dir / "error_analysis_segments.csv")

    with open(res_dir / "evaluation_metrics.json", "r", encoding="utf-8") as f:
        eval_metrics = json.load(f)
    with open(res_dir / "model_selection.json", "r", encoding="utf-8") as f:
        selection_report = json.load(f)
    with open(res_dir / "leakage_audit.json", "r", encoding="utf-8") as f:
        leakage_audit = json.load(f)
    with open(res_dir / "dataset_audit.json", "r", encoding="utf-8") as f:
        dataset_audit = json.load(f)
    with open(res_dir / "failure_case_studies.json", "r", encoding="utf-8") as f:
        failure_cases = json.load(f)

    traces_store = joblib.load(models_dir / "baseline_models" / "forecast_traces.joblib")

    return {
        "grid_df": grid_df,
        "forecasts_df": forecasts_df,
        "comparison_df": comparison_df,
        "tuning_df": tuning_df,
        "cf_val_df": cf_val_df,
        "daily_err_df": daily_err_df,
        "hourly_err_df": hourly_err_df,
        "segment_err_df": segment_err_df,
        "eval_metrics": eval_metrics,
        "selection_report": selection_report,
        "leakage_audit": leakage_audit,
        "dataset_audit": dataset_audit,
        "failure_cases": failure_cases,
        "traces_store": traces_store,
    }


@st.cache_resource(show_spinner=False)
def load_estimator_bundle(model_name: str):
    p = estimator_bundle_path(model_name)
    if p.exists():
        return joblib.load(p)
    return None


def _set_demo_date(target: date) -> None:
    st.session_state["picked_date"] = target


def main() -> None:
    required_file = resolve_path("results/forecasts.csv")
    if not required_file.exists():
        st.error(
            "Pre-computed forecast artifacts not found. Run `python run.py --stage all` first."
        )
        st.stop()

    state = load_application_state()
    selected_final_name = state["selection_report"]["selected_model"]["model_name"]
    forecasts_df = state["forecasts_df"]
    available_dates = sorted(forecasts_df["forecast_date"].unique())
    all_models = list(forecasts_df["model_name"].unique())
    priority = [selected_final_name, "Weekly Seasonal Naive"]
    ordered_models = [m for m in priority if m in all_models] + [m for m in all_models if m not in priority]

    min_date = date.fromisoformat(available_dates[0])
    max_date = date.fromisoformat(available_dates[-1])
    if "picked_date" not in st.session_state:
        st.session_state["picked_date"] = min_date

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <svg width="32" height="32" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                    <rect width="36" height="36" rx="9" fill="#DBEAFE"/>
                    <circle cx="18" cy="18" r="10.5" stroke="#2563EB" stroke-width="2.2"/>
                    <circle cx="18" cy="18" r="2.2" fill="#2563EB"/>
                    <path d="M9.5 19.5L14 16L17.5 19L22.5 12.5L26.5 15.5" stroke="#1D4ED8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <div>
                    <div class="sidebar-brand-title">Bike-Share Ops</div>
                    <div class="sidebar-brand-sub">Capital Bikeshare • 24h Planner</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Quick Demo Dates")
        st.button(
            "Normal Day (2012-12-14)",
            on_click=_set_demo_date,
            args=(date(2012, 12, 14),),
            width="stretch",
        )
        st.button(
            "Christmas (2012-12-25)",
            on_click=_set_demo_date,
            args=(date(2012, 12, 25),),
            width="stretch",
        )
        st.button(
            "Post-Holiday (2012-12-26)",
            on_click=_set_demo_date,
            args=(date(2012, 12, 26),),
            width="stretch",
        )

        st.markdown("---")
        picked_date = st.date_input(
            "Date Picker",
            min_value=min_date,
            max_value=max_date,
            key="picked_date",
            help="Select any date in the 28-day held-out evaluation window (2012-12-04 to 2012-12-31).",
        )
        if isinstance(picked_date, (list, tuple)):
            picked_date = picked_date[0] if picked_date else min_date
        if picked_date is None:
            picked_date = min_date
        chosen_date = picked_date.strftime("%Y-%m-%d")
        if chosen_date not in available_dates:
            chosen_date = available_dates[0]

        chosen_model = st.selectbox(
            "Model Selector",
            options=ordered_models,
            index=0,
            help="Switch between the primary model, Weekly Seasonal Naive baseline, and alternative models.",
        )
        show_pi = st.checkbox("Show Expected Range (90%)", value=True)

        st.markdown("---")
        st.markdown("**28-Day Test Error Summary**")
        m_test = state["eval_metrics"]["models"][chosen_model]["test"]["hourly"]
        day_sub = forecasts_df[
            (forecasts_df["forecast_date"] == chosen_date) & (forecasts_df["model_name"] == chosen_model)
        ]
        day_valid = day_sub[day_sub["is_observed"] & day_sub["abs_error"].notna()]
        day_mae_txt = f"{float(day_valid['abs_error'].mean()):.1f}" if len(day_valid) > 0 else "N/A"

        st.markdown(
            f"""
            <div class="sidebar-metric-grid">
                <div class="sidebar-metric-card">
                    <div class="sidebar-metric-label">Test MAE</div>
                    <div class="sidebar-metric-value">{m_test['mae']:.2f}</div>
                </div>
                <div class="sidebar-metric-card">
                    <div class="sidebar-metric-label">Test RMSE</div>
                    <div class="sidebar-metric-value">{m_test['rmse']:.2f}</div>
                </div>
                <div class="sidebar-metric-card">
                    <div class="sidebar-metric-label">Test WAPE</div>
                    <div class="sidebar-metric-value">{m_test['wape_pct']:.1f}%</div>
                </div>
                <div class="sidebar-metric-card">
                    <div class="sidebar-metric-label">Selected Day MAE</div>
                    <div class="sidebar-metric-value">{day_mae_txt}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Primary Model: {selected_final_name} • Evaluation Window: 2012-12-04 to 2012-12-31"
        )

    # Top header placed cleanly above st.tabs so tabs never clip under Streamlit's top bar
    td_header = pd.Timestamp(chosen_date)
    day_cal_h = state["grid_df"][state["grid_df"]["date"] == td_header].iloc[0]
    day_kind_h = "Public Holiday" if int(day_cal_h["holiday"]) == 1 else ("Working Day" if int(day_cal_h["workingday"]) == 1 else "Weekend")
    origin_ts_h = (td_header - pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(
        f"""
        <div class="planner-header">
            <h1>Bike-Share Demand Planner</h1>
            <p>Explainable hourly demand forecasting and operational planning</p>
            <span class="demo-badge">Historical Evaluation Mode • {chosen_date} ({td_header.strftime('%A')}, {day_kind_h}) • Model: {chosen_model} • Issued: {origin_ts_h}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_planner, tab_whatif, tab_lab = st.tabs([
        "Daily Demand Planner",
        "Verify Explanations (What-If)",
        "Technical Laboratory",
    ])

    with tab_planner:
        render_operations_dashboard(
            grid_df=state["grid_df"],
            forecasts_df=state["forecasts_df"],
            comparison_df=state["comparison_df"],
            eval_metrics=state["eval_metrics"],
            selection_report=state["selection_report"],
            estimator_loader=load_estimator_bundle,
            traces_store=state["traces_store"],
            chosen_date=chosen_date,
            chosen_model=chosen_model,
            show_pi=show_pi,
        )

    with tab_whatif:
        render_what_if_tab(
            grid_df=state["grid_df"],
            forecasts_df=state["forecasts_df"],
            selection_report=state["selection_report"],
            estimator_loader=load_estimator_bundle,
            chosen_date=chosen_date,
            chosen_model=chosen_model,
        )

    with tab_lab:
        render_technical_lab(
            grid_df=state["grid_df"],
            forecasts_df=state["forecasts_df"],
            comparison_df=state["comparison_df"],
            tuning_df=state["tuning_df"],
            eval_metrics=state["eval_metrics"],
            selection_report=state["selection_report"],
            leakage_audit=state["leakage_audit"],
            dataset_audit=state["dataset_audit"],
            cf_val_df=state["cf_val_df"],
            daily_err_df=state["daily_err_df"],
            hourly_err_df=state["hourly_err_df"],
            segment_err_df=state["segment_err_df"],
            failure_cases=state["failure_cases"],
            selected_estimator_bundle=load_estimator_bundle(selected_final_name),
        )


if __name__ == "__main__":
    main()
