"""System-wide operational recommendation layer.

All recommendations are derived from the selected model's 24-hour predictions
and forecast-time uncertainty signals. Because the UCI Bike Sharing dataset
contains system-wide aggregated counts without station IDs, coordinates, or
origin-destination flows, recommendations remain strictly at the city-wide
operational planning level.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def generate_operator_recommendations(
    day_preds: pd.DataFrame,
    uncertainty_info: Dict[str, Any],
    comparable_day_mean_total: float | None = None,
) -> Dict[str, Any]:
    """Generate concise, actionable system-wide recommendations for operations staff."""
    df = day_preds.sort_values("hour").copy()
    preds = df["predicted"].to_numpy(dtype=float)
    hours = df["hour"].to_numpy(dtype=int)

    total_pred = float(np.sum(preds))
    top3 = df.nlargest(3, "predicted")
    peak_hours = [int(h) for h in top3["hour"].tolist()]
    peak_vals = [float(v) for v in top3["predicted"].tolist()]
    max_hr = peak_hours[0]
    max_val = peak_vals[0]

    actions: List[str] = []

    # Morning peak readiness (6-10 AM)
    morning_mask = (hours >= 6) & (hours <= 10)
    morning_peak_hr = int(hours[morning_mask][np.argmax(preds[morning_mask])])
    morning_peak_val = float(np.max(preds[morning_mask]))

    # Evening peak readiness (16-20 PM)
    evening_mask = (hours >= 16) & (hours <= 20)
    evening_peak_hr = int(hours[evening_mask][np.argmax(preds[evening_mask])])
    evening_peak_val = float(np.max(preds[evening_mask]))

    # Midday / sustained load (10-16)
    sustained_hours = int(np.sum(preds >= 300))

    if max_hr in [7, 8, 9]:
        actions.append(
            f"Prioritize pre-morning fleet readiness before {max_hr:02d}:00, when system-wide demand is projected to peak at ~{max_val:.0f} rentals/hr."
        )
    elif max_hr in [17, 18, 19]:
        actions.append(
            f"Prioritize afternoon-to-evening fleet rebalancing and maintenance clearance before {max_hr:02d}:00 (projected peak ~{max_val:.0f} rentals/hr)."
        )
    else:
        actions.append(
            f"Prepare for a midday/leisure peak around {max_hr:02d}:00 (~{max_val:.0f} rentals/hr), with secondary peaks at {peak_hours[1]:02d}:00 and {peak_hours[2]:02d}:00."
        )

    # Secondary commute window check
    if morning_peak_val >= 250 and max_hr not in [7, 8, 9]:
        actions.append(
            f"Ensure morning commuter readiness ahead of {morning_peak_hr:02d}:00 (~{morning_peak_val:.0f} rentals/hr)."
        )
    if evening_peak_val >= 250 and max_hr not in [17, 18, 19]:
        actions.append(
            f"Maintain evening peak capacity ahead of {evening_peak_hr:02d}:00 (~{evening_peak_val:.0f} rentals/hr)."
        )

    # Sustained demand period
    if sustained_hours >= 6:
        actions.append(
            f"Expect a sustained high-demand window ({sustained_hours} hours above 300 rentals/hr); schedule routine maintenance outside peak daytime hours."
        )
    elif total_pred < 2500:
        actions.append(
            "Overall projected volume is relatively light (~{:.0f} daily rentals); favorable window for preventive fleet inspection and battery/hardware servicing.".format(total_pred)
        )

    # Comparable day context
    if comparable_day_mean_total and comparable_day_mean_total > 0:
        pct_diff = 100.0 * (total_pred - comparable_day_mean_total) / comparable_day_mean_total
        if pct_diff >= 15.0:
            actions.append(
                f"Projected daily volume ({total_pred:,.0f}) is {pct_diff:.1f}% above comparable recent days ({comparable_day_mean_total:,.0f}); plan extra operational buffer."
            )
        elif pct_diff <= -15.0:
            actions.append(
                f"Projected daily volume ({total_pred:,.0f}) is {abs(pct_diff):.1f}% below comparable recent days ({comparable_day_mean_total:,.0f}); avoid over-allocating peak staffing."
            )

    # Uncertainty / unusual-day monitoring
    if uncertainty_info.get("is_unusual", False):
        actions.append(
            "Monitor live morning checkouts closely: this date has limited comparable history or unusual recent demand shifts, so actual demand may diverge from the point forecast."
        )
    else:
        actions.append(
            "Monitor local morning weather conditions before peak hours, as the operational model does not ingest live future weather forecasts."
        )

    return {
        "primary_headline": actions[0],
        "actions": actions,
        "scope_note": (
            "Recommendations are system-wide operational plans only. Because the dataset reports "
            "city-wide aggregated hourly rentals without station IDs, coordinates, or origin-destination "
            "flows, station-level bike redistribution quantities cannot be legitimately derived."
        ),
    }
