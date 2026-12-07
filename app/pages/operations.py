"""Page 1: Daily Demand Planner for Bike-Share Operations Staff."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import streamlit as st

from app.components.charts import plot_day_contributions, plot_hourly_forecast
from src.explainability import (
    aggregate_grouped_contributions,
    compute_comparable_day_reference,
    compute_ml_attributions,
    explain_baseline_day,
    explain_ml_day,
    explain_ts_day,
    format_grouped_driver_bullet,
)
from src.feature_engineering import FeatureConfig, HUMAN_FEATURE_NAMES, build_feature_matrix
from src.recommendations import generate_operator_recommendations
from src.uncertainty import assess_forecast_time_uncertainty


def _operator_friendly_method_label(raw_method: str) -> str:
    """Translate technical explanation method names into plain operator labels."""
    if "TreeSHAP" in raw_method:
        return "Learned Historical & Calendar Factor Breakdown"
    if "Linear Coefficient" in raw_method:
        return "Linear Historical & Calendar Factor Breakdown"
    if "weekly_seasonal_naive" in raw_method:
        return "Same Hour Last Week Lookup"
    if "daily_seasonal_naive" in raw_method or "persistence" in raw_method:
        return "Most Recent Prior Day Lookup"
    if "moving_average" in raw_method:
        return "Recent Historical Average"
    return "Trend, Seasonal & Calendar Decomposition"


def _build_explanation_for_day(
    selected_model: str,
    day_preds: pd.DataFrame,
    date_str: str,
    grid_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    estimator_loader: Any,
    traces_store: Dict[str, Any],
    uncertainty_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Dispatch model-specific explanation strictly matching the selected model."""
    comp_ref = compute_comparable_day_reference(grid_df, pd.Timestamp(date_str))
    cat = str(day_preds["model_category"].iloc[0])

    if cat == "Feature-Based ML":
        bundle = estimator_loader(selected_model)
        if bundle is not None:
            est = bundle["estimators_by_date"][date_str]
            fcols = bundle["feature_columns"]
            base_type = bundle["base_model_type"]
            day_feats = feat_df[feat_df["dteday"] == date_str].sort_values("hr").reset_index(drop=True)
            attrs = compute_ml_attributions(est, base_type, day_feats, fcols)
            exp = explain_ml_day(day_preds, day_feats, attrs, comp_ref, uncertainty_info)
            exp["_ml_attrs"] = attrs
            exp["_day_feats"] = day_feats
            exp["_comp_ref"] = comp_ref
            return exp

    df_with_trace = day_preds.sort_values("hour").copy()
    traces = [traces_store.get((selected_model, date_str, int(h)), {}) for h in df_with_trace["hour"]]
    if cat == "Baseline":
        df_with_trace["trace"] = traces
        exp = explain_baseline_day(df_with_trace, comp_ref, uncertainty_info)
        exp["_traces"] = traces
        exp["_comp_ref"] = comp_ref
        return exp
    df_with_trace["ts_components"] = traces
    exp = explain_ts_day(df_with_trace, comp_ref, uncertainty_info)
    exp["_ts_components"] = traces
    exp["_comp_ref"] = comp_ref
    return exp


def _explain_single_hour(
    inspect_hr: int,
    day_preds: pd.DataFrame,
    explanation: Dict[str, Any],
) -> Dict[str, Any]:
    """Return dynamic model-derived explanation for any inspected hour (0..23)."""
    df = day_preds.sort_values("hour").reset_index(drop=True)
    row_pred = df[df["hour"] == inspect_hr].iloc[0]
    pred_val = float(row_pred["predicted"])
    actual_val = float(row_pred["actual"]) if bool(row_pred["is_observed"]) and pd.notna(row_pred["actual"]) else None
    comp_hr_val = float(explanation["_comp_ref"]["comparable_hourly_means"].get(inspect_hr, pred_val))
    pi_lo = float(row_pred["pi_lower"]) if "pi_lower" in row_pred and pd.notna(row_pred["pi_lower"]) else None
    pi_hi = float(row_pred["pi_upper"]) if "pi_upper" in row_pred and pd.notna(row_pred["pi_upper"]) else None

    reasons: List[str] = []
    if "_ml_attrs" in explanation:
        attrs = explanation["_ml_attrs"]
        day_feats = explanation["_day_feats"]
        idx = int(df.index[df["hour"] == inspect_hr][0])
        hr_contribs = attrs["contrib_matrix"][idx, :]
        fnames = attrs["feature_names"]
        row_feat = day_feats.iloc[idx]
        grouped_hr = aggregate_grouped_contributions(hr_contribs, fnames, min_abs=1.0)[:3]
        reasons = [
            format_grouped_driver_bullet(grp, gval, row_feat, is_hourly=True)
            for grp, gval in grouped_hr
        ]
    elif "_traces" in explanation:
        tr = explanation["_traces"][inspect_hr] or {}
        if tr.get("contributing_observations"):
            obs_str = ", ".join([f"{ts[:10]}: {v:.0f}" for ts, v in tr["contributing_observations"]])
            reasons.append(f"Average of {tr['n_contributing']} prior observations at {inspect_hr:02d}:00 ({obs_str}) = {pred_val:.0f} bikes.")
        else:
            ref_ts = tr.get("reference_timestamp", "historical reference")
            ref_val = tr.get("reference_value", pred_val)
            reasons.append(f"Copied directly from historical reference {ref_ts} ({ref_val:.0f} bikes).")
    elif "_ts_components" in explanation:
        c = explanation["_ts_components"][inspect_hr] or {}
        if "seasonal" in c:
            reasons.append(f"Smoothed demand level ({c['level']:.0f}) plus weekly hour-of-week offset ({c['seasonal']:+.0f}) = {pred_val:.0f} bikes.")
        else:
            reasons.append(f"24h seasonal baseline ({c.get('ar_seasonal_base', pred_val):.0f}) plus calendar schedule effect ({c.get('calendar_exog_effect', 0.0):+.0f}) = {pred_val:.0f} bikes.")

    return {
        "hour_label": f"{inspect_hr:02d}:00",
        "predicted": pred_val,
        "actual": actual_val,
        "comparable_hour_avg": comp_hr_val,
        "pi_lower": pi_lo,
        "pi_upper": pi_hi,
        "reasons": reasons,
    }


def render_operations_dashboard(
    grid_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    eval_metrics: Dict[str, Any],
    selection_report: Dict[str, Any],
    estimator_loader: Any,
    traces_store: Dict[str, Any],
    chosen_date: str | None = None,
    chosen_model: str | None = None,
    show_pi: bool = True,
) -> None:
    """Render Daily Demand Planner tab for bike-share operations staff."""
    selected_final_name = selection_report["selected_model"]["model_name"]
    if chosen_date is None:
        chosen_date = sorted(forecasts_df["forecast_date"].unique())[0]
    if chosen_model is None:
        chosen_model = selected_final_name

    day_preds = (
        forecasts_df[
            (forecasts_df["forecast_date"] == chosen_date) & (forecasts_df["model_name"] == chosen_model)
        ]
        .sort_values("hour")
        .reset_index(drop=True)
    )

    td = pd.Timestamp(chosen_date)
    uncertainty_info = assess_forecast_time_uncertainty(grid_df, td)
    day_cal = grid_df[grid_df["date"] == td].iloc[0]
    day_kind = "Public Holiday" if int(day_cal["holiday"]) == 1 else ("Working Day" if int(day_cal["workingday"]) == 1 else "Weekend")

    fc_dict = selection_report["selected_model"]["feature_config"]
    fcfg = FeatureConfig(
        lags=tuple(fc_dict["lags"]),
        include_rolling_summaries=bool(fc_dict["include_rolling_summaries"]),
        include_cyclical=bool(fc_dict["include_cyclical"]),
        include_numeric_calendar=bool(fc_dict["include_numeric_calendar"]),
        include_domain_interactions=bool(fc_dict["include_domain_interactions"]),
    )
    feat_df = build_feature_matrix(grid_df, fcfg=fcfg)

    explanation = _build_explanation_for_day(
        chosen_model,
        day_preds,
        chosen_date,
        grid_df,
        feat_df,
        estimator_loader,
        traces_store,
        uncertainty_info,
    )

    # (a) Top KPI Cards + 3-Column Operational Shift Breakdown
    pred_full_total = float(day_preds["predicted"].sum())
    comp_total = float(explanation["comparable_daily_total"])
    vs_comp_pct = 100.0 * (pred_full_total - comp_total) / comp_total if comp_total > 0 else 0.0
    vs_comp_pill = (
        f'<span class="pill-green">{vs_comp_pct:+.1f}% vs typical</span>'
        if abs(vs_comp_pct) < 15.0
        else f'<span class="pill-amber">{vs_comp_pct:+.1f}% vs typical</span>'
    )

    peak1 = explanation["peak_explanations"][0]
    obs_rows = day_preds[day_preds["is_observed"] & day_preds["actual"].notna()]
    n_obs_hrs = int(len(obs_rows))
    if n_obs_hrs == 24:
        actual_label = f"{float(obs_rows['actual'].sum()):,.0f}"
        actual_sub = "All 24 hours observed"
        diff_val = pred_full_total - float(obs_rows["actual"].sum())
        diff_label = f"{diff_val:+,.0f}"
        diff_sub = "Predicted − Actual (24h)"
    elif n_obs_hrs > 0:
        matched_pred = float(obs_rows["predicted"].sum())
        actual_sum = float(obs_rows["actual"].sum())
        actual_label = f"{actual_sum:,.0f}*"
        actual_sub = f"Incomplete: {n_obs_hrs}/24 hrs observed"
        diff_val = matched_pred - actual_sum
        diff_label = f"{diff_val:+,.0f}*"
        diff_sub = f"Matched {n_obs_hrs}h comparison"
    else:
        actual_label = "Unavailable"
        actual_sub = "0/24 hours observed"
        diff_label = "N/A"
        diff_sub = "Actuals unavailable"

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Predicted Total</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{pred_full_total:,.0f}</span>{vs_comp_pill}</div>'
            f'<div class="kpi-sub">Typical comparable day: {comp_total:,.0f}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Peak Predicted Hour</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{peak1["predicted"]:,.0f}</span>'
            f'<span class="pill-blue">{peak1["hour_label"]}</span></div>'
            f'<div class="kpi-sub">Actual at {peak1["hour_label"]}: {peak1["actual"] if peak1["actual"] is not None else "Unavailable"}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Actual Total</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{actual_label}</span></div>'
            f'<div class="kpi-sub">{actual_sub}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Forecast Difference</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{diff_label}</span></div>'
            f'<div class="kpi-sub">{diff_sub} • {chosen_model}</div></div>',
            unsafe_allow_html=True,
        )
    with k5:
        rel_pill_cls = "pill-amber" if uncertainty_info["is_unusual"] else "pill-green"
        rel_sub = "Limited historical examples" if uncertainty_info["is_unusual"] else "Typical calendar pattern"
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Reliability Status</div>'
            f'<div class="kpi-value-row"><span class="kpi-value">{uncertainty_info["status"]}</span>'
            f'<span class="{rel_pill_cls}">{day_kind}</span></div>'
            f'<div class="kpi-sub">{rel_sub}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # 3-Column Operational Shift Breakdown
    shifts = [
        ("Morning Shift (06:00–11:59)", 6, 11),
        ("Afternoon Shift (12:00–17:59)", 12, 17),
        ("Night Shift (18:00–23:59)", 18, 23),
    ]
    s_cols = st.columns(3)
    for idx, (s_title, h_start, h_end) in enumerate(shifts):
        s_df = day_preds[(day_preds["hour"] >= h_start) & (day_preds["hour"] <= h_end)]
        s_sum = float(s_df["predicted"].sum())
        s_share = 100.0 * s_sum / pred_full_total if pred_full_total > 0 else 0.0
        s_peak_row = s_df.loc[s_df["predicted"].idxmax()]
        with s_cols[idx]:
            st.markdown(
                f'<div class="shift-card">'
                f'<div class="shift-title">{s_title}</div>'
                f'<div class="shift-val">{s_sum:,.0f} <span style="font-size:0.85rem;font-weight:500;color:#64748b;">({s_share:.0f}% of day)</span></div>'
                f'<div class="shift-sub">Shift peak at {int(s_peak_row["hour"]):02d}:00 (~{float(s_peak_row["predicted"]):,.0f} bikes/hr)</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("")

    # (b) Full-Width 24-Hour Chart + Interactive Inspect Specific Hour Selector
    with st.container(border=True):
        if n_obs_hrs < 24:
            st.info(
                f"Note: {24 - n_obs_hrs} hourly observation(s) are missing from the raw dataset on {chosen_date}. "
                "Missing actuals appear as gaps (not zero) and are excluded from error calculations."
            )

        default_hr = int(peak1["hour"])
        inspect_hr = st.selectbox(
            "Inspect Specific Hour",
            options=list(range(24)),
            index=default_hr,
            format_func=lambda h: f"{h:02d}:00" + (" (Predicted Peak)" if h == default_hr else ""),
            help="Select any hour (00:00–23:00) to highlight it on the chart and inspect its hour-level forecast drivers.",
        )

        fig_hourly = plot_hourly_forecast(day_preds, chosen_model, show_pi=show_pi, highlight_hour=int(inspect_hr))
        st.plotly_chart(fig_hourly, width="stretch", config={"displayModeBar": False})

        hr_info = _explain_single_hour(int(inspect_hr), day_preds, explanation)
        act_hr_txt = f"{hr_info['actual']:.0f} rentals" if hr_info["actual"] is not None else "Unavailable"
        rng_txt = (
            f"{hr_info['pi_lower']:.0f} – {hr_info['pi_upper']:.0f} rentals"
            if hr_info["pi_lower"] is not None
            else "N/A"
        )
        ic1, ic2 = st.columns([1.0, 2.1])
        with ic1:
            st.markdown(
                f"**Inspected Hour: {hr_info['hour_label']}**  \n"
                f"Predicted: **{hr_info['predicted']:.0f} rentals**  \n"
                f"Actual: **{act_hr_txt}**  \n"
                f"Expected Range: **{rng_txt}** (Typical avg: {hr_info['comparable_hour_avg']:.0f})"
            )
        with ic2:
            st.markdown("**Why the model predicts this level for " + hr_info["hour_label"] + ":**")
            for r_txt in hr_info["reasons"]:
                st.markdown(f"- {r_txt}")

    # (c) & (d) Two-Column Masonry Layout (eliminates vertical gap under Top 3 Peak Hours)
    recs = generate_operator_recommendations(
        day_preds,
        uncertainty_info,
        comparable_day_mean_total=explanation["comparable_daily_total"],
    )

    col_left, col_right = st.columns([1.08, 1.0])
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="card-title">Top 3 Peak Hours</div>', unsafe_allow_html=True)
            rows_html = ""
            for p in explanation["peak_explanations"]:
                act_s = f"{p['actual']:.0f}" if p["actual"] is not None else "Unavailable"
                if p["actual"] is not None and p["pi_lower"] is not None and p["pi_upper"] is not None:
                    inside = p["pi_lower"] <= p["actual"] <= p["pi_upper"]
                    st_pill = '<span class="pill-green">In Range</span>' if inside else '<span class="pill-amber">Outside Range</span>'
                else:
                    st_pill = f'<span class="pill-blue">Rank #{p["rank"]}</span>'
                pi_s = f"{p['pi_lower']:.0f}–{p['pi_upper']:.0f}" if p["pi_lower"] is not None else "N/A"
                rows_html += (
                    f"<tr>"
                    f"<td><strong>#{p['rank']}</strong></td>"
                    f"<td><strong>{p['hour_label']}</strong><br><span style='font-size:0.74rem;color:#64748b;'>Range: {pi_s}</span></td>"
                    f"<td><strong>{p['predicted']:.0f}</strong></td>"
                    f"<td>{act_s}</td>"
                    f"<td>{st_pill}</td>"
                    f"<td>{p['explanation_summary']}</td>"
                    f"</tr>"
                )
            st.markdown(
                f"""
                <table class="peak-table">
                    <thead>
                        <tr><th>Rank</th><th>Hour</th><th>Predicted</th><th>Actual</th><th>Status</th><th>Main Driver</th></tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown('<div class="card-title">Plain-Language Forecast Explanation</div>', unsafe_allow_html=True)
            st.caption(f"Method: **{_operator_friendly_method_label(explanation['method'])}**")
            st.write(explanation["day_summary"])
            for b in explanation["day_factor_bullets"]:
                st.markdown(f"- {b}")
            if explanation["group_contributions"]:
                fig_c = plot_day_contributions(explanation["group_contributions"])
                st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})
            st.caption(explanation["attribution_caveat"])

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="card-title">Operator Action Plan</div>', unsafe_allow_html=True)
            st.markdown(f"**{recs['primary_headline']}**")
            for act in recs["actions"][1:]:
                st.markdown(f"- {act}")
            css_cls = "status-caution" if uncertainty_info["is_unusual"] else "status-normal"
            st.markdown(f'<div class="{css_cls}">{uncertainty_info["operator_message"]}</div>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown(f'<div class="weather-note">{uncertainty_info["weather_limitation"]}</div>', unsafe_allow_html=True)
            st.caption(recs["scope_note"])

        with st.container(border=True):
            st.markdown('<div class="card-title">Peak-Hour Explanations</div>', unsafe_allow_html=True)
            for p in explanation["peak_explanations"]:
                actual_txt = f"{p['actual']:.0f}" if p["actual"] is not None else "Unavailable"
                pi_txt = f" | Expected range: [{p['pi_lower']:.0f}, {p['pi_upper']:.0f}]" if p["pi_lower"] is not None else ""
                with st.container(border=True):
                    st.markdown(f"**Peak #{p['rank']}: {p['hour_label']}**")
                    st.markdown(
                        f"Predicted: **{p['predicted']:.0f} bikes** | Actual: **{actual_txt}**  \n"
                        f"Typical comparable hour: {p['reference_comparable_hour']:.0f}{pi_txt}"
                    )
                    for r in p["top_contributions"]:
                        st.markdown(f"- {r['plain_text']}")

    # (e) 28-Day Held-Out Test Summary inside Clean Expander
    m_test = eval_metrics["models"][chosen_model]["test"]["hourly"]
    m_daily = eval_metrics["models"][chosen_model]["test"]["daily"]
    m_pi = eval_metrics["models"][chosen_model]["test"].get("prediction_intervals", {})
    pi_cov_txt = f"{m_pi.get('empirical_coverage_pct', 'N/A')}%" if m_pi else "N/A"

    with st.expander("Model Accuracy & Evaluation Summary"):
        st.markdown(f"**28-Day Held-Out Test Performance — {chosen_model}**")
        e1, e2, e3, e4, e5, e6 = st.columns(6)
        e1.metric("Test Hourly MAE", f"{m_test['mae']:.2f}")
        e2.metric("Test Hourly RMSE", f"{m_test['rmse']:.2f}")
        e3.metric("Test WAPE", f"{m_test['wape_pct']:.2f}%")
        e4.metric("Test Bias", f"{m_test['bias']:+.2f}")
        e5.metric("Daily Agg. MAE", f"{m_daily['mae']:.1f}")
        e6.metric("Valid Test Slots", f"{m_test['n_valid']} / {m_test['n_total_slots']}")
        st.caption(
            f"Incomplete actual days disclosed: "
            f"{', '.join([d['date'] + ' (' + str(d['observed_hours']) + '/24h)' for d in m_daily['incomplete_dates']])} | "
            f"Empirical range coverage (90% nominal): **{pi_cov_txt}**. "
            "Open the Technical Laboratory tab above for full tuning, leakage, and failure diagnostics."
        )
