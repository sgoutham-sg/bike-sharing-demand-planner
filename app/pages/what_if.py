"""Tab 2: Interactive Verify Explanations (What-If) Counterfactual Simulator."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from app.components.charts import plot_whatif_comparison
from src.baseline_models import get_all_baselines
from src.feature_engineering import FeatureConfig, build_features_for_origin
from src.time_series_models import EXOG_CALENDAR_COLS, _prepare_contiguous_history, _prepare_future_exog


def _apply_schedule_override(df: pd.DataFrame, override: str) -> pd.DataFrame:
    out = df.copy()
    if override == "Force Public Holiday":
        out["holiday"] = 1
        out["workingday"] = 0
        if "is_morning_rush" in out.columns:
            out["is_morning_rush"] = 0
        if "is_evening_rush" in out.columns:
            out["is_evening_rush"] = 0
        if "is_rush_hour" in out.columns:
            out["is_rush_hour"] = 0
        if "is_weekend_midday" in out.columns:
            out["is_weekend_midday"] = out["hr"].between(10, 17).astype(int)
        if "workingday_x_hr" in out.columns:
            out["workingday_x_hr"] = out["hr"]
    elif override == "Force Regular Working Day":
        out["holiday"] = 0
        out["workingday"] = 1
        if "is_weekend" in out.columns:
            out["is_weekend"] = 0
        if "is_morning_rush" in out.columns:
            out["is_morning_rush"] = out["hr"].isin([7, 8, 9]).astype(int)
        if "is_evening_rush" in out.columns:
            out["is_evening_rush"] = out["hr"].isin([17, 18, 19]).astype(int)
        if "is_rush_hour" in out.columns:
            out["is_rush_hour"] = out["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)
        if "is_weekend_midday" in out.columns:
            out["is_weekend_midday"] = 0
        if "workingday_x_hr" in out.columns:
            out["workingday_x_hr"] = 24 + out["hr"]
    return out


def _simulate_what_if(
    chosen_model: str,
    chosen_date: str,
    day_preds: pd.DataFrame,
    grid_df: pd.DataFrame,
    fcfg: FeatureConfig,
    estimator_loader: Any,
    last_week_pct: int,
    yesterday_pct: int,
    schedule_override: str,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Run live counterfactual prediction using only pre-origin forecast inputs."""
    td = pd.Timestamp(chosen_date).normalize()
    orig_preds = day_preds.sort_values("hour")["predicted"].to_numpy(dtype=float)
    cat = str(day_preds["model_category"].iloc[0])

    if (
        last_week_pct == 0
        and yesterday_pct == 0
        and schedule_override == "Keep Scheduled"
    ):
        return orig_preds, orig_preds.copy(), "No input changes applied yet—adjust sliders or schedule above to run a live What-If test."

    lw_factor = 1.0 + (last_week_pct / 100.0)
    yd_factor = 1.0 + (yesterday_pct / 100.0)

    if cat == "Feature-Based ML":
        bundle = estimator_loader(chosen_model)
        if bundle is not None:
            est = bundle["estimators_by_date"][chosen_date]
            fcols = bundle["feature_columns"]
            day_feats = build_features_for_origin(grid_df, td, fcfg=fcfg).sort_values("hr").reset_index(drop=True)

            if "lag_168h" in day_feats.columns and last_week_pct != 0:
                day_feats["lag_168h"] = day_feats["lag_168h"] * lw_factor
            if "lag_24h" in day_feats.columns and yesterday_pct != 0:
                day_feats["lag_24h"] = day_feats["lag_24h"] * yd_factor
            if "rolling_mean_24h_prev_day" in day_feats.columns and yesterday_pct != 0:
                day_feats["rolling_mean_24h_prev_day"] = day_feats["rolling_mean_24h_prev_day"] * yd_factor

            day_feats = _apply_schedule_override(day_feats, schedule_override)
            mod_preds = np.clip(np.asarray(est.predict(day_feats[fcols]), dtype=float), 0.0, None)
            note = (
                f"Re-ran `{chosen_model}` live with modified forecast-origin inputs "
                f"(Last week: {last_week_pct:+d}%, Yesterday: {yesterday_pct:+d}%, Schedule: {schedule_override})."
            )
            return orig_preds, mod_preds, note

    if cat == "Baseline":
        baseline_map = {b.name: b for b in get_all_baselines()}
        model_obj = baseline_map.get(chosen_model)
        if model_obj is not None:
            hist_mod = grid_df[grid_df["date"] < td].copy()
            target_mod = grid_df[grid_df["date"] == td].sort_values("hr").copy()

            if last_week_pct != 0:
                lw_date = td - pd.Timedelta(days=7)
                mask_lw = (hist_mod["date"] == lw_date) & hist_mod["cnt"].notna()
                hist_mod.loc[mask_lw, "cnt"] = hist_mod.loc[mask_lw, "cnt"] * lw_factor
            if yesterday_pct != 0:
                yd_date = td - pd.Timedelta(days=1)
                mask_yd = (hist_mod["date"] == yd_date) & hist_mod["cnt"].notna()
                hist_mod.loc[mask_yd, "cnt"] = hist_mod.loc[mask_yd, "cnt"] * yd_factor

            target_mod = _apply_schedule_override(target_mod, schedule_override)
            mod_raw, _ = model_obj.predict_day(hist_mod, target_mod)
            mod_preds = np.clip(np.asarray(mod_raw, dtype=float), 0.0, None)
            note = (
                f"Re-evaluated `{chosen_model}` live. Notice how baseline lookups respond strictly to their "
                f"reference lag day and ignore calendar schedule overrides."
            )
            return orig_preds, mod_preds, note

    # Classical Time-Series fallback (live re-forecast on perturbed historical buffer)
    hist_mod = grid_df[grid_df["date"] < td].copy()
    target_mod = grid_df[grid_df["date"] == td].sort_values("hr").copy()
    if last_week_pct != 0:
        lw_date = td - pd.Timedelta(days=7)
        mask_lw = (hist_mod["date"] == lw_date) & hist_mod["cnt"].notna()
        hist_mod.loc[mask_lw, "cnt"] = hist_mod.loc[mask_lw, "cnt"] * lw_factor
    if yesterday_pct != 0:
        yd_date = td - pd.Timedelta(days=1)
        mask_yd = (hist_mod["date"] == yd_date) & hist_mod["cnt"].notna()
        hist_mod.loc[mask_yd, "cnt"] = hist_mod.loc[mask_yd, "cnt"] * yd_factor
    target_mod = _apply_schedule_override(target_mod, schedule_override)

    if "ETS" in chosen_model:
        hist_sub = _prepare_contiguous_history(hist_mod, window_days=56)
        fit_res = ExponentialSmoothing(
            hist_sub["cnt"].to_numpy(dtype=float),
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=168,
            initialization_method="heuristic",
        ).fit(optimized=True, use_brute=False)
        mod_preds = np.clip(np.asarray(fit_res.forecast(24), dtype=float), 0.0, None)
    else:
        use_exog = "SARIMAX" in chosen_model
        hist_sub = _prepare_contiguous_history(hist_mod, window_days=28)
        ex_h = hist_sub[EXOG_CALENDAR_COLS].to_numpy(dtype=float) if use_exog else None
        ex_f = _prepare_future_exog(target_mod).to_numpy(dtype=float) if use_exog else None
        res = SARIMAX(
            hist_sub["cnt"].to_numpy(dtype=float),
            exog=ex_h,
            order=(1, 0, 1),
            seasonal_order=(1, 1, 0, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=25)
        mod_preds = np.clip(np.asarray(res.get_forecast(steps=24, exog=ex_f).predicted_mean, dtype=float), 0.0, None)

    note = f"Re-ran `{chosen_model}` live with perturbed pre-origin history and schedule inputs."
    return orig_preds, mod_preds, note


def render_what_if_tab(
    grid_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    selection_report: Dict[str, Any],
    estimator_loader: Any,
    chosen_date: str,
    chosen_model: str,
) -> None:
    """Render Tab 2: Interactive Verify Explanations (What-If) simulator."""
    st.markdown(
        f"Test how **{chosen_model}** responds on **{chosen_date}** when yesterday's demand, "
        "last week's demand, or the day's schedule changes—using only pre-origin inputs (no future weather)."
    )

    day_preds = (
        forecasts_df[
            (forecasts_df["forecast_date"] == chosen_date) & (forecasts_df["model_name"] == chosen_model)
        ]
        .sort_values("hour")
        .reset_index(drop=True)
    )

    fc_dict = selection_report["selected_model"]["feature_config"]
    fcfg = FeatureConfig(
        lags=tuple(fc_dict["lags"]),
        include_rolling_summaries=bool(fc_dict["include_rolling_summaries"]),
        include_cyclical=bool(fc_dict["include_cyclical"]),
        include_numeric_calendar=bool(fc_dict["include_numeric_calendar"]),
        include_domain_interactions=bool(fc_dict["include_domain_interactions"]),
    )

    with st.container(border=True):
        st.markdown('<div class="card-title">Adjust Forecast-Time Inputs</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.0, 1.0, 1.1])
        with c1:
            last_week_pct = st.slider(
                "Last Week's Same-Hour Demand",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                format="%+d%%",
                help="Scales the demand observed 7 days before the target date.",
            )
        with c2:
            yesterday_pct = st.slider(
                "Yesterday's Same-Hour Demand",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                format="%+d%%",
                help="Scales yesterday's observed demand prior to the forecast origin.",
            )
        with c3:
            schedule_override = st.selectbox(
                "Override Schedule",
                options=["Keep Scheduled", "Force Public Holiday", "Force Regular Working Day"],
                index=0,
                help="Tests how the model adjusts commute peaks vs. holiday/leisure curves.",
            )

    orig_preds, mod_preds, sim_note = _simulate_what_if(
        chosen_model=chosen_model,
        chosen_date=chosen_date,
        day_preds=day_preds,
        grid_df=grid_df,
        fcfg=fcfg,
        estimator_loader=estimator_loader,
        last_week_pct=last_week_pct,
        yesterday_pct=yesterday_pct,
        schedule_override=schedule_override,
    )

    orig_total = float(np.sum(orig_preds))
    mod_total = float(np.sum(mod_preds))
    delta_total = mod_total - orig_total
    delta_pct = 100.0 * delta_total / orig_total if orig_total > 0 else 0.0
    delta_pill = (
        f'<span class="pill-green">{delta_pct:+.1f}%</span>'
        if delta_total >= 0
        else f'<span class="pill-amber">{delta_pct:+.1f}%</span>'
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Original Forecast Total</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{orig_total:,.0f}</span></div>'
            f'<div class="kpi-sub">Baseline 24h prediction for {chosen_date}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Modified What-If Total</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{mod_total:,.0f}</span>{delta_pill}</div>'
            f'<div class="kpi-sub">Updated 24h prediction under modified inputs</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Actual Model Change</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{delta_total:+,.0f}</span></div>'
            f'<div class="kpi-sub">Net 24h change ({delta_pct:+.1f}%)</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    with st.container(border=True):
        st.info(sim_note)
        hours = day_preds.sort_values("hour")["hour"].astype(int).tolist()
        fig_wi = plot_whatif_comparison(hours, orig_preds.tolist(), mod_preds.tolist(), chosen_model)
        st.plotly_chart(fig_wi, width="stretch", config={"displayModeBar": False})

    with st.expander("Hour-by-Hour What-If Comparison Table"):
        comp_tbl = pd.DataFrame({
            "Hour": [f"{h:02d}:00" for h in hours],
            "Original Forecast": np.round(orig_preds, 1),
            "What-If Forecast": np.round(mod_preds, 1),
            "Difference": np.round(mod_preds - orig_preds, 1),
        })
        st.dataframe(comp_tbl, width="stretch", hide_index=True)
