"""Model-faithful explainability engine across all model families.

Generates day-level and top-3 peak-hour explanations derived strictly from each
selected model's actual internal mechanism:
- Tree-based ML (XGBoost, LightGBM, RF, ET, HistGB): exact TreeSHAP attributions
- Linear ML (Ridge Regression): exact standardized coefficient * (x - mean) contributions
- Baselines: exact historical reference timestamps, values, and averaging formulas
- Classical Time-Series (ETS, SARIMA, SARIMAX): level, trend, seasonal, and exogenous components
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import shap

from src.feature_engineering import HUMAN_FEATURE_NAMES


# Group correlated features into distinct semantic concepts (prevents duplicate bullets/bars)
OPERATOR_GROUP_MAP: Dict[str, str] = {
    "hr": "Commute / Leisure Hour Window",
    "hr_sin": "Commute / Leisure Hour Window",
    "hr_cos": "Commute / Leisure Hour Window",
    "workingday_x_hr": "Commute / Leisure Hour Window",
    "is_rush_hour": "Commute / Leisure Hour Window",
    "is_morning_rush": "Commute / Leisure Hour Window",
    "is_evening_rush": "Commute / Leisure Hour Window",
    "is_weekend_midday": "Commute / Leisure Hour Window",
    "workingday": "Public Holiday & Weekend Effect",
    "is_weekend": "Public Holiday & Weekend Effect",
    "holiday": "Public Holiday & Weekend Effect",
    "weekday": "Public Holiday & Weekend Effect",
    "weekday_sin": "Public Holiday & Weekend Effect",
    "weekday_cos": "Public Holiday & Weekend Effect",
    "mnth": "Season & Month Effect",
    "mnth_sin": "Season & Month Effect",
    "mnth_cos": "Season & Month Effect",
    "season": "Season & Month Effect",
    "yr": "Multi-Year Ridership Growth",
    "lag_24h": "Recent Ridership Momentum",
    "lag_48h": "Recent Ridership Momentum",
    "lag_168h": "Recent Ridership Momentum",
    "lag_336h": "Recent Ridership Momentum",
    "rolling_mean_7d_same_hour": "Recent Ridership Momentum",
    "rolling_std_7d_same_hour": "Recent Ridership Momentum",
    "rolling_mean_28d_same_hour": "Recent Ridership Momentum",
    "rolling_mean_24h_prev_day": "Recent Ridership Momentum",
    "rolling_mean_7d_overall": "Recent Ridership Momentum",
    "trend_7d_vs_28d_same_hour": "Recent Ridership Momentum",
    "same_hour_same_workingday_mean_28d": "Comparable-Day Schedule Profile",
}


MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}


def aggregate_grouped_contributions(
    contribs_1d: np.ndarray,
    feature_names: List[str],
    min_abs: float = 1e-6,
) -> List[Tuple[str, float]]:
    """Aggregate raw feature attributions into distinct semantic groups and sort by |impact|."""
    group_totals: Dict[str, float] = {}
    for j, fname in enumerate(feature_names):
        grp = OPERATOR_GROUP_MAP.get(fname, HUMAN_FEATURE_NAMES.get(fname, fname))
        group_totals[grp] = group_totals.get(grp, 0.0) + float(contribs_1d[j])
    filtered = [(g, v) for g, v in group_totals.items() if abs(v) >= min_abs]
    return sorted(filtered, key=lambda kv: abs(kv[1]), reverse=True)


def format_grouped_driver_bullet(
    group_name: str,
    val: float,
    row_context: pd.Series,
    is_hourly: bool = False,
) -> str:
    """Format a concise, action-oriented bullet for a semantic driver group."""
    mnth = int(row_context.get("mnth", 12))
    mnth_name = MONTH_NAMES.get(mnth, "Current month")
    hol = int(row_context.get("holiday", 0))
    wd = int(row_context.get("workingday", 1))
    hr = int(row_context.get("hr", 0))
    is_up = val >= 0

    if group_name == "Season & Month Effect":
        season_desc = f"{mnth_name} winter seasonality" if mnth in (12, 1, 2) else f"{mnth_name} seasonal baseline"
        verb = "lifts" if is_up else "lowers"
        reason = f"{season_desc} {verb} expected volume."
    elif group_name == "Recent Ridership Momentum":
        reason = (
            "Recent prior-day and past-week demand points to higher ridership."
            if is_up
            else "Recent prior-day and past-week demand pulls expectations down."
        )
    elif group_name == "Comparable-Day Schedule Profile":
        if is_hourly and pd.notna(row_context.get("same_hour_same_workingday_mean_28d")):
            ref_v = float(row_context["same_hour_same_workingday_mean_28d"])
            reason = (
                f"Comparable days average ~{ref_v:.0f} bikes at {hr:02d}:00, supporting high demand."
                if is_up
                else f"Comparable days average ~{ref_v:.0f} bikes at {hr:02d}:00, keeping demand modest."
            )
        else:
            reason = (
                "Comparable recent days show strong ridership across this schedule."
                if is_up
                else "Comparable recent days show lighter demand for this day type."
            )
    elif group_name == "Public Holiday & Weekend Effect":
        if hol == 1:
            reason = "Public holiday schedule reduces typical weekday commuter demand." if not is_up else "Public holiday schedule increases leisure demand."
        elif wd == 0:
            reason = "Weekend schedule shifts demand away from peak weekday commuting." if not is_up else "Weekend schedule boosts midday leisure riding."
        else:
            reason = "Regular working-day schedule supports commuter volume." if is_up else "Working-day calendar adjustment tempers volume."
    elif group_name == "Commute / Leisure Hour Window":
        if is_hourly:
            if wd == 1 and hr in (7, 8, 9):
                reason = "Morning commute rush drives high demand." if is_up else "Morning commute window moderates demand."
            elif wd == 1 and hr in (17, 18, 19):
                reason = "Evening commute rush drives high demand." if is_up else "Evening commute window moderates demand."
            elif wd == 0 and 10 <= hr <= 17:
                reason = "Midday weekend/holiday leisure window lifts demand." if is_up else "Midday leisure window tempers volume."
            else:
                reason = "Time-of-day ridership curve lifts this hour." if is_up else "Time-of-day curve reduces off-peak volume."
        else:
            reason = "Commute and peak-hour timing elevates daily demand." if is_up else "Hourly schedule distribution lowers daily volume."
    elif group_name == "Multi-Year Ridership Growth":
        reason = "2012 system adoption runs higher than 2011 historical baselines." if is_up else "Historical year adjustment lowers the baseline."
    else:
        reason = "Increases expected demand." if is_up else "Reduces expected demand."

    impact_str = f"{val:+,.0f} bikes" if not is_hourly else f"{val:+.0f} bikes"
    return f"**{group_name} ({impact_str}):** {reason}"


def compute_comparable_day_reference(
    grid_df: pd.DataFrame,
    target_date: pd.Timestamp,
    lookback_days: int = 60,
) -> Dict[str, Any]:
    """Compute historical comparable-day total and per-hour means strictly prior to target_date."""
    td = pd.Timestamp(target_date).normalize()
    target_row = grid_df[grid_df["date"] == td].iloc[0]
    wd_status = int(target_row["workingday"])

    hist = grid_df[
        (grid_df["date"] < td)
        & (grid_df["date"] >= td - pd.Timedelta(days=lookback_days))
        & (grid_df["is_observed"])
        & (grid_df["workingday"] == wd_status)
    ]
    if len(hist) < 48:
        hist = grid_df[(grid_df["date"] < td) & (grid_df["is_observed"]) & (grid_df["workingday"] == wd_status)]

    # Average per hour across comparable days, then sum to 24h comparable total
    hourly_means = hist.groupby("hr")["cnt"].mean().reindex(range(24)).fillna(hist["cnt"].mean())
    comp_total = float(hourly_means.sum())
    n_comp_days = int(hist["date"].nunique())
    day_type_label = "working days" if wd_status == 1 else "weekends/holidays"

    return {
        "workingday": wd_status,
        "day_type_label": day_type_label,
        "n_comparable_days": n_comp_days,
        "comparable_daily_total": round(comp_total, 1),
        "comparable_hourly_means": {int(h): round(float(v), 1) for h, v in hourly_means.items()},
    }


def compute_ml_attributions(
    estimator: Any,
    model_type: str,
    X_day: pd.DataFrame,
    feature_names: List[str],
) -> Dict[str, Any]:
    """Compute exact per-hour feature attributions for tree or linear ML models."""
    if model_type == "Ridge Regression":
        imputer = estimator.named_steps["imputer"]
        scaler = estimator.named_steps["scaler"]
        ridge = estimator.named_steps["model"]
        X_imp = imputer.transform(X_day[feature_names])
        X_scaled = scaler.transform(X_imp)
        coefs = np.asarray(ridge.coef_, dtype=float)
        base_value = float(ridge.intercept_)
        contrib_matrix = X_scaled * coefs[None, :]
        raw_preds = np.asarray(estimator.predict(X_day[feature_names]), dtype=float)
        method = "Linear Coefficient Attribution (standardized relative to training mean)"
    else:
        # Handle Pipeline-wrapped tree ensembles (Random Forest, Extra Trees) vs direct tree models
        if hasattr(estimator, "named_steps"):
            imputer = estimator.named_steps["imputer"]
            tree_model = estimator.named_steps["model"]
            X_input = imputer.transform(X_day[feature_names])
        else:
            tree_model = estimator
            X_input = X_day[feature_names]

        explainer = shap.TreeExplainer(tree_model)
        shap_vals = explainer.shap_values(X_input)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        contrib_matrix = np.asarray(shap_vals, dtype=float)
        ev = explainer.expected_value
        base_value = float(np.asarray(ev).ravel()[0])
        raw_preds = np.asarray(estimator.predict(X_day[feature_names]), dtype=float)
        method = "TreeSHAP Additive Feature Attribution"

    reconstructed = base_value + contrib_matrix.sum(axis=1)
    max_recon_err = float(np.max(np.abs(reconstructed - raw_preds)))

    return {
        "method": method,
        "base_value": base_value,
        "contrib_matrix": contrib_matrix,  # shape (24, n_features)
        "raw_predictions": raw_preds,
        "reconstructed_predictions": reconstructed,
        "max_reconstruction_error": max_recon_err,
        "feature_names": feature_names,
    }


def _format_plain_feature_reason(
    feat_name: str,
    contrib: float,
    feat_val: float,
    row_context: pd.Series,
) -> str:
    """Translate a technical feature contribution into plain operator-facing language."""
    hr = int(row_context["hr"])
    wd = int(row_context["workingday"])
    hol = int(row_context["holiday"])
    direction = "increases" if contrib >= 0 else "reduces"
    sign_str = f"{contrib:+.0f}"

    if feat_name in ("hr", "hr_sin", "hr_cos", "workingday_x_hr"):
        return f"Typical ridership pattern at {hr:02d}:00 ({sign_str} bikes relative to model baseline)."
    if feat_name in ("is_morning_rush", "is_evening_rush", "is_rush_hour"):
        if int(round(feat_val)) == 1:
            return f"Commute rush-hour schedule {direction} expected demand by {abs(contrib):.0f} bikes."
        return f"Non-rush-hour time slot ({sign_str} bikes)."
    if feat_name == "is_weekend_midday":
        if int(round(feat_val)) == 1:
            return f"Weekend/holiday midday leisure window adds {abs(contrib):.0f} bikes."
        return f"Outside weekend midday window ({sign_str} bikes)."
    if feat_name in ("workingday", "is_weekend"):
        label = "working day" if wd == 1 else "non-working day"
        return f"Calendar classification as a {label} {direction} the prediction by {abs(contrib):.0f} bikes."
    if feat_name == "holiday":
        if hol == 1:
            return f"Public holiday status {direction} projected demand by {abs(contrib):.0f} bikes."
        return f"Non-holiday calendar day ({sign_str} bikes)."
    if feat_name == "lag_24h":
        return (
            f"Yesterday's same-hour ridership ({feat_val:.0f} bikes) {direction} "
            f"today's estimate by {abs(contrib):.0f} bikes."
            if np.isfinite(feat_val)
            else f"Missing yesterday same-hour record ({sign_str} bikes)."
        )
    if feat_name == "lag_168h":
        return (
            f"Last week's same-hour ridership ({feat_val:.0f} bikes) {direction} "
            f"the estimate by {abs(contrib):.0f} bikes."
            if np.isfinite(feat_val)
            else f"Missing prior-week same-hour record ({sign_str} bikes)."
        )
    if feat_name == "same_hour_same_workingday_mean_28d":
        return (
            f"Recent comparable-day average at {hr:02d}:00 ({feat_val:.0f} bikes) {direction} "
            f"the prediction by {abs(contrib):.0f} bikes."
            if np.isfinite(feat_val)
            else f"Comparable-day recent average ({sign_str} bikes)."
        )
    if feat_name in ("rolling_mean_7d_same_hour", "rolling_mean_28d_same_hour"):
        desc = HUMAN_FEATURE_NAMES.get(feat_name, feat_name)
        return (
            f"{desc} ({feat_val:.0f} bikes) {direction} the forecast by {abs(contrib):.0f} bikes."
            if np.isfinite(feat_val)
            else f"{desc} ({sign_str} bikes)."
        )
    if feat_name in ("rolling_mean_24h_prev_day", "rolling_mean_7d_overall", "trend_7d_vs_28d_same_hour"):
        desc = HUMAN_FEATURE_NAMES.get(feat_name, feat_name)
        return f"{desc} {direction} the forecast by {abs(contrib):.0f} bikes."
    if feat_name == "yr":
        return f"2012 vs 2011 overall ridership growth {direction} the forecast by {abs(contrib):.0f} bikes."
    if feat_name in ("mnth", "mnth_sin", "mnth_cos", "season"):
        return f"Seasonal/monthly demand level {direction} the forecast by {abs(contrib):.0f} bikes."

    desc = HUMAN_FEATURE_NAMES.get(feat_name, feat_name)
    return f"{desc} {direction} the forecast by {abs(contrib):.0f} bikes."


def explain_ml_day(
    day_preds: pd.DataFrame,
    day_features: pd.DataFrame,
    attributions: Dict[str, Any],
    comp_ref: Dict[str, Any],
    uncertainty_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Build day-level and top-3 peak-hour plain-language explanations for ML models."""
    df = day_preds.sort_values("hour").reset_index(drop=True)
    feat_df = day_features.sort_values("hr").reset_index(drop=True)
    contrib_mat = attributions["contrib_matrix"]
    feature_names = attributions["feature_names"]
    base_val = float(attributions["base_value"])

    pred_total = float(df["predicted"].sum())
    model_base_total = 24.0 * base_val
    comp_total = float(comp_ref["comparable_daily_total"])
    diff_vs_comp = pred_total - comp_total
    pct_vs_comp = 100.0 * diff_vs_comp / comp_total if comp_total > 0 else 0.0

    # Aggregate 24-hour contributions into distinct semantic groups
    daily_raw_contribs = contrib_mat.sum(axis=0)
    sorted_groups = aggregate_grouped_contributions(daily_raw_contribs, feature_names, min_abs=1.0)
    top_positive = [(g, round(v, 1)) for g, v in sorted_groups if v > 5.0][:3]
    top_negative = [(g, round(v, 1)) for g, v in sorted_groups if v < -5.0][:3]

    direction_word = "higher" if diff_vs_comp >= 0 else "lower"
    day_summary = (
        f"Total predicted demand ({pred_total:,.0f} rentals) is {abs(diff_vs_comp):,.0f} rentals "
        f"({abs(pct_vs_comp):.1f}%) {direction_word} than a typical recent {comp_ref['day_type_label'][:-1]} "
        f"({comp_total:,.0f} rentals across {comp_ref['n_comparable_days']} comparable days)."
    )

    sample_ctx = feat_df.iloc[0]
    factor_bullets: List[str] = [
        format_grouped_driver_bullet(grp, val, sample_ctx, is_hourly=False)
        for grp, val in sorted_groups[:4]
        if abs(val) >= 10.0
    ]

    # Top 3 peak hours from THIS model's predictions
    top3_idx = np.argsort(-df["predicted"].to_numpy())[:3]
    peak_explanations: List[Dict[str, Any]] = []
    for rank, idx in enumerate(top3_idx, start=1):
        row_pred = df.iloc[idx]
        row_feat = feat_df.iloc[idx]
        hr = int(row_pred["hour"])
        pred_val = float(row_pred["predicted"])
        actual_val = float(row_pred["actual"]) if bool(row_pred["is_observed"]) else None
        comp_hr_val = comp_ref["comparable_hourly_means"].get(hr, base_val)

        # Aggregate hourly contributions into distinct semantic groups (max 3 concise bullets)
        hr_contribs = contrib_mat[idx, :]
        grouped_hr = aggregate_grouped_contributions(hr_contribs, feature_names, min_abs=1.0)[:3]
        reasons: List[Dict[str, Any]] = []
        for grp, gval in grouped_hr:
            reasons.append({
                "factor": grp,
                "contribution": round(gval, 1),
                "plain_text": format_grouped_driver_bullet(grp, gval, row_feat, is_hourly=True),
            })

        summary_line = "; ".join([f"{r['factor']} ({r['contribution']:+.0f} bikes)" for r in reasons[:2]]) + "."
        peak_explanations.append({
            "rank": rank,
            "hour": hr,
            "hour_label": f"{hr:02d}:00",
            "predicted": round(pred_val, 1),
            "actual": round(actual_val, 1) if actual_val is not None else None,
            "reference_comparable_hour": round(float(comp_hr_val), 1),
            "model_baseline": round(base_val, 1),
            "pi_lower": round(float(row_pred["pi_lower"]), 1) if "pi_lower" in row_pred and pd.notna(row_pred["pi_lower"]) else None,
            "pi_upper": round(float(row_pred["pi_upper"]), 1) if "pi_upper" in row_pred and pd.notna(row_pred["pi_upper"]) else None,
            "top_contributions": reasons,
            "explanation_summary": summary_line,
        })

    return {
        "model_name": str(df["model_name"].iloc[0]),
        "method": attributions["method"],
        "predicted_daily_total": round(pred_total, 1),
        "comparable_daily_total": round(comp_total, 1),
        "model_base_daily_total": round(model_base_total, 1),
        "day_summary": day_summary,
        "day_factor_bullets": factor_bullets,
        "top_positive_factors": top_positive,
        "top_negative_factors": top_negative,
        "group_contributions": [(g, round(v, 1)) for g, v in sorted_groups],
        "peak_explanations": peak_explanations,
        "reliability_note": uncertainty_info["operator_message"],
        "weather_limitation": uncertainty_info["weather_limitation"],
        "attribution_caveat": (
            "Feature contributions quantify how the model weighted forecast-time inputs relative to its baseline; "
            "they reflect learned statistical associations rather than causal impacts."
        ),
    }


def explain_baseline_day(
    day_preds: pd.DataFrame,
    comp_ref: Dict[str, Any],
    uncertainty_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate exact mathematical explanations for baseline models."""
    df = day_preds.sort_values("hour").reset_index(drop=True)
    model_name = str(df["model_name"].iloc[0])
    pred_total = float(df["predicted"].sum())
    comp_total = float(comp_ref["comparable_daily_total"])
    diff_vs_comp = pred_total - comp_total
    pct_vs_comp = 100.0 * diff_vs_comp / comp_total if comp_total > 0 else 0.0
    direction_word = "higher" if diff_vs_comp >= 0 else "lower"

    traces = df["trace"].tolist()
    sample_trace = traces[0] if traces else {}
    method = sample_trace.get("method", "baseline")

    if method == "weekly_seasonal_naive":
        ref_dates = sorted({str(t.get("reference_timestamp", ""))[:10] for t in traces if t.get("reference_timestamp")})
        day_summary = (
            f"Weekly Seasonal Naive sets each hour directly equal to the same hour one week earlier "
            f"({', '.join(ref_dates)}). Total forecast ({pred_total:,.0f} rentals) is {abs(diff_vs_comp):,.0f} "
            f"({abs(pct_vs_comp):.1f}%) {direction_word} than the recent comparable-day average ({comp_total:,.0f})."
        )
        bullets = [
            f"Each hourly forecast is copied directly from 7 days prior (same weekday and hour).",
            f"No calendar adjustments, trend terms, or multi-week smoothing are applied.",
        ]
    elif method in ("daily_seasonal_naive", "persistence"):
        ref_dates = sorted({str(t.get("reference_timestamp", ""))[:10] for t in traces if t.get("reference_timestamp")})
        day_summary = (
            f"{model_name} copies each hour from the most recent prior observation ({', '.join(ref_dates)}). "
            f"Total forecast ({pred_total:,.0f}) is {abs(diff_vs_comp):,.0f} ({abs(pct_vs_comp):.1f}%) "
            f"{direction_word} than the comparable-day average ({comp_total:,.0f})."
        )
        bullets = [
            f"Forecast reflects yesterday's demand profile; if yesterday differed in working-day status, errors can be large.",
        ]
    else:
        day_summary = (
            f"{model_name} averages historical observations strictly before the forecast origin. "
            f"Total forecast ({pred_total:,.0f}) is {abs(diff_vs_comp):,.0f} ({abs(pct_vs_comp):.1f}%) "
            f"{direction_word} than the comparable-day average ({comp_total:,.0f})."
        )
        bullets = [
            "Each hour equals the arithmetic mean of the contributing historical observations at that hour.",
        ]

    top3_idx = np.argsort(-df["predicted"].to_numpy())[:3]
    peak_explanations: List[Dict[str, Any]] = []
    for rank, idx in enumerate(top3_idx, start=1):
        row_pred = df.iloc[idx]
        hr = int(row_pred["hour"])
        pred_val = float(row_pred["predicted"])
        actual_val = float(row_pred["actual"]) if bool(row_pred["is_observed"]) else None
        tr = row_pred["trace"] or {}
        comp_hr_val = comp_ref["comparable_hourly_means"].get(hr, pred_val)

        if "contributing_observations" in tr and tr["contributing_observations"]:
            obs_str = ", ".join([f"{ts[:10]}: {v:.0f}" for ts, v in tr["contributing_observations"]])
            summary_line = f"Average of {tr['n_contributing']} historical observations at {hr:02d}:00 ({obs_str}) = {pred_val:.0f} bikes."
            reasons = [{"factor": "Historical average inputs", "contribution": round(pred_val - comp_hr_val, 1), "plain_text": summary_line}]
        else:
            ref_ts = tr.get("reference_timestamp", "historical fallback")
            ref_val = tr.get("reference_value", pred_val)
            fb = tr.get("fallback", "none")
            fb_note = "" if fb == "none" else f" (fallback applied: {fb})"
            summary_line = (
                f"Expected to match the historical reference at {ref_ts} ({ref_val:.0f} bikes){fb_note}."
            )
            reasons = [{"factor": f"Historical reference ({ref_ts})", "contribution": round(pred_val - comp_hr_val, 1), "plain_text": summary_line}]

        peak_explanations.append({
            "rank": rank,
            "hour": hr,
            "hour_label": f"{hr:02d}:00",
            "predicted": round(pred_val, 1),
            "actual": round(actual_val, 1) if actual_val is not None else None,
            "reference_comparable_hour": round(float(comp_hr_val), 1),
            "model_baseline": round(float(comp_hr_val), 1),
            "pi_lower": round(float(row_pred["pi_lower"]), 1) if "pi_lower" in row_pred and pd.notna(row_pred["pi_lower"]) else None,
            "pi_upper": round(float(row_pred["pi_upper"]), 1) if "pi_upper" in row_pred and pd.notna(row_pred["pi_upper"]) else None,
            "top_contributions": reasons,
            "explanation_summary": summary_line,
        })

    return {
        "model_name": model_name,
        "method": f"Exact Mathematical Baseline Formula ({method})",
        "predicted_daily_total": round(pred_total, 1),
        "comparable_daily_total": round(comp_total, 1),
        "model_base_daily_total": round(comp_total, 1),
        "day_summary": day_summary,
        "day_factor_bullets": bullets,
        "top_positive_factors": [],
        "top_negative_factors": [],
        "group_contributions": [],
        "peak_explanations": peak_explanations,
        "reliability_note": uncertainty_info["operator_message"],
        "weather_limitation": uncertainty_info["weather_limitation"],
        "attribution_caveat": "Baseline predictions follow a deterministic historical lookup or averaging rule.",
    }


def explain_ts_day(
    day_preds: pd.DataFrame,
    comp_ref: Dict[str, Any],
    uncertainty_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate component-based explanations for ETS, SARIMA, or SARIMAX."""
    df = day_preds.sort_values("hour").reset_index(drop=True)
    model_name = str(df["model_name"].iloc[0])
    pred_total = float(df["predicted"].sum())
    comp_total = float(comp_ref["comparable_daily_total"])
    diff_vs_comp = pred_total - comp_total
    pct_vs_comp = 100.0 * diff_vs_comp / comp_total if comp_total > 0 else 0.0
    direction_word = "higher" if diff_vs_comp >= 0 else "lower"

    comps = df["ts_components"].tolist()
    if "seasonal" in (comps[0] or {}):
        level_sum = sum(float(c.get("level", 0.0)) for c in comps)
        seas_sum = sum(float(c.get("seasonal", 0.0)) for c in comps)
        day_summary = (
            f"{model_name} decomposes demand into a smoothed level ({level_sum:,.0f} daily base) plus "
            f"a weekly seasonal adjustment ({seas_sum:+,.0f} rentals). Total forecast ({pred_total:,.0f}) "
            f"is {abs(diff_vs_comp):,.0f} ({abs(pct_vs_comp):.1f}%) {direction_word} than comparable days ({comp_total:,.0f})."
        )
        bullets = [
            f"Recent smoothed baseline level contributes ~{level_sum:,.0f} rentals across 24 hours.",
            f"168-hour weekly seasonal profile contributes {seas_sum:+,.0f} rentals for this day of week.",
        ]
    else:
        exog_sum = sum(float(c.get("calendar_exog_effect", 0.0)) for c in comps)
        ar_sum = sum(float(c.get("ar_seasonal_base", 0.0)) for c in comps)
        day_summary = (
            f"{model_name} projects {pred_total:,.0f} rentals from autoregressive 24h seasonal dynamics "
            f"({ar_sum:,.0f}) and calendar effects ({exog_sum:+,.0f}), which is {abs(diff_vs_comp):,.0f} "
            f"({abs(pct_vs_comp):.1f}%) {direction_word} than comparable days ({comp_total:,.0f})."
        )
        bullets = [
            f"Autoregressive 24h seasonal trajectory projects {ar_sum:,.0f} rentals.",
            f"Known-in-advance calendar schedule effect contributes {exog_sum:+,.0f} rentals.",
        ]

    top3_idx = np.argsort(-df["predicted"].to_numpy())[:3]
    peak_explanations: List[Dict[str, Any]] = []
    for rank, idx in enumerate(top3_idx, start=1):
        row_pred = df.iloc[idx]
        hr = int(row_pred["hour"])
        pred_val = float(row_pred["predicted"])
        actual_val = float(row_pred["actual"]) if bool(row_pred["is_observed"]) else None
        c = row_pred["ts_components"] or {}
        comp_hr_val = comp_ref["comparable_hourly_means"].get(hr, pred_val)

        if "seasonal" in c:
            summary_line = (
                f"Smoothed series level ({c['level']:.0f}) + weekly seasonal effect at {hr:02d}:00 ({c['seasonal']:+.0f}) "
                f"yields {pred_val:.0f} bikes."
            )
            reasons = [
                {"factor": "Smoothed series level", "contribution": c["level"], "plain_text": f"Current smoothed level: {c['level']:.0f} bikes/hr."},
                {"factor": "Weekly seasonal component", "contribution": c["seasonal"], "plain_text": f"Same-weekday hourly seasonal offset: {c['seasonal']:+.0f} bikes."},
            ]
        else:
            summary_line = (
                f"24h seasonal AR base ({c.get('ar_seasonal_base', pred_val):.0f}) + calendar schedule effect "
                f"({c.get('calendar_exog_effect', 0.0):+.0f}) yields {pred_val:.0f} bikes."
            )
            reasons = [
                {"factor": "24h seasonal AR trajectory", "contribution": c.get("ar_seasonal_base", pred_val), "plain_text": f"Autoregressive seasonal base: {c.get('ar_seasonal_base', pred_val):.0f} bikes."},
                {"factor": "Calendar schedule adjustment", "contribution": c.get("calendar_exog_effect", 0.0), "plain_text": f"Calendar effect: {c.get('calendar_exog_effect', 0.0):+.0f} bikes."},
            ]

        peak_explanations.append({
            "rank": rank,
            "hour": hr,
            "hour_label": f"{hr:02d}:00",
            "predicted": round(pred_val, 1),
            "actual": round(actual_val, 1) if actual_val is not None else None,
            "reference_comparable_hour": round(float(comp_hr_val), 1),
            "model_baseline": round(float(comp_hr_val), 1),
            "pi_lower": round(float(row_pred["pi_lower"]), 1) if "pi_lower" in row_pred and pd.notna(row_pred["pi_lower"]) else None,
            "pi_upper": round(float(row_pred["pi_upper"]), 1) if "pi_upper" in row_pred and pd.notna(row_pred["pi_upper"]) else None,
            "top_contributions": reasons,
            "explanation_summary": summary_line,
        })

    return {
        "model_name": model_name,
        "method": "Time-Series Component Decomposition",
        "predicted_daily_total": round(pred_total, 1),
        "comparable_daily_total": round(comp_total, 1),
        "model_base_daily_total": round(comp_total, 1),
        "day_summary": day_summary,
        "day_factor_bullets": bullets,
        "top_positive_factors": [],
        "top_negative_factors": [],
        "group_contributions": [],
        "peak_explanations": peak_explanations,
        "reliability_note": uncertainty_info["operator_message"],
        "weather_limitation": uncertainty_info["weather_limitation"],
        "attribution_caveat": "Time-series explanations decompose the forecast into historical level, seasonal, and known calendar components.",
    }
