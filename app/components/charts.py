"""Reusable Plotly visualizations styled to match the clean slate/blue operational UI."""

from __future__ import annotations

from typing import List, Tuple
import pandas as pd
import plotly.graph_objects as go


def plot_hourly_forecast(
    day_df: pd.DataFrame,
    model_name: str,
    show_pi: bool = True,
    highlight_hour: int | None = None,
) -> go.Figure:
    """24-hour predicted-versus-actual Plotly chart preserving missing actuals as gaps."""
    df = day_df.sort_values("hour").copy()
    hours = df["hour"].tolist()
    hour_labels = [f"{int(h):02d}:00" for h in hours]
    preds = df["predicted"].tolist()
    # Explicitly pass None where actual is unavailable so Plotly leaves a gap (never 0)
    actuals = [
        float(r["actual"]) if bool(r["is_observed"]) and pd.notna(r["actual"]) else None
        for _, r in df.iterrows()
    ]

    fig = go.Figure()

    if show_pi and "pi_lower" in df.columns and "pi_upper" in df.columns and df["pi_lower"].notna().all():
        fig.add_trace(
            go.Scatter(
                x=hours + hours[::-1],
                y=df["pi_upper"].tolist() + df["pi_lower"].tolist()[::-1],
                fill="toself",
                fillcolor="rgba(147, 197, 253, 0.28)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Prediction Interval (90%)",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=hours,
            y=preds,
            mode="lines",
            name=f"Predicted ({model_name})",
            line=dict(color="#2563eb", width=2.8, shape="spline", smoothing=0.35),
            hovertemplate="Hour %{x:02d}:00<br>Predicted: %{y:.0f} rentals<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=hours,
            y=actuals,
            mode="lines+markers",
            name="Actual",
            connectgaps=False,
            line=dict(color="#475569", width=2.2, dash="dash"),
            marker=dict(size=5, symbol="circle", color="#475569"),
            hovertemplate="Hour %{x:02d}:00<br>Actual: %{y:.0f} rentals<extra></extra>",
        )
    )

    # Highlight top 3 predicted peaks on the predicted curve
    top3 = df.nlargest(3, "predicted")
    fig.add_trace(
        go.Scatter(
            x=top3["hour"].tolist(),
            y=top3["predicted"].tolist(),
            mode="markers",
            name="Top 3 Peaks",
            marker=dict(
                size=10,
                symbol="circle",
                color="#2563eb",
                line=dict(color="#ffffff", width=2),
            ),
            hovertemplate="Peak Hour %{x:02d}:00<br>Predicted: %{y:.0f} rentals<extra></extra>",
        )
    )

    if highlight_hour is not None and highlight_hour in df["hour"].values:
        h_row = df[df["hour"] == highlight_hour].iloc[0]
        fig.add_vrect(
            x0=highlight_hour - 0.45,
            x1=highlight_hour + 0.45,
            fillcolor="rgba(37, 99, 235, 0.08)",
            line_width=1,
            line_color="rgba(37, 99, 235, 0.35)",
        )
        fig.add_trace(
            go.Scatter(
                x=[int(highlight_hour)],
                y=[float(h_row["predicted"])],
                mode="markers",
                name=f"Inspected ({int(highlight_hour):02d}:00)",
                marker=dict(
                    size=14,
                    symbol="diamond",
                    color="#f59e0b",
                    line=dict(color="#1e293b", width=1.8),
                ),
                hovertemplate="Inspected Hour %{x:02d}:00<br>Predicted: %{y:.0f} rentals<extra></extra>",
            )
        )

    fig.update_layout(
        xaxis=dict(
            title="Hours",
            tickmode="array",
            tickvals=hours,
            ticktext=hour_labels,
            range=[-0.4, 23.4],
            showgrid=False,
            tickfont=dict(size=11, color="#475569"),
            title_font=dict(size=12, color="#475569"),
        ),
        yaxis=dict(
            title="Bike Rentals",
            rangemode="tozero",
            gridcolor="#f1f5f9",
            zerolinecolor="#e2e8f0",
            tickfont=dict(size=11, color="#475569"),
            title_font=dict(size=12, color="#475569"),
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color="#334155"),
        ),
        margin=dict(l=45, r=20, t=24, b=85),
        height=410,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_day_contributions(
    group_contribs: List[Tuple[str, float]],
    title: str = "Main Factors Shaping Today's Forecast",
) -> go.Figure:
    """Horizontal bar chart of grouped daily factor contributions with padded X-axis."""
    filtered = [(g, v) for g, v in group_contribs if abs(v) >= 5.0][:6]
    if not filtered:
        filtered = group_contribs[:6]
    labels = [g for g, _ in filtered][::-1]
    vals = [v for _, v in filtered][::-1]
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in vals]

    min_val = min(vals) if vals else 0.0
    max_val = max(vals) if vals else 0.0
    x_min = min_val * 1.28 if min_val < 0 else -max(max_val * 0.08, 40.0)
    x_max = max_val * 1.28 if max_val > 0 else max(abs(min_val) * 0.08, 40.0)

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.0f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.1f} rentals<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#1e293b")),
        xaxis=dict(
            title="Contribution (daily rentals)",
            range=[x_min, x_max],
            zeroline=True,
            zerolinecolor="#94a3b8",
            gridcolor="#f1f5f9",
        ),
        yaxis=dict(title="", automargin=True),
        margin=dict(l=20, r=45, t=42, b=35),
        height=320,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_whatif_comparison(
    hours: List[int],
    orig_preds: List[float],
    mod_preds: List[float],
    model_name: str,
) -> go.Figure:
    """Dual-line Plotly chart comparing Original Forecast vs. Modified What-If Forecast."""
    hour_labels = [f"{int(h):02d}:00" for h in hours]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=orig_preds,
            mode="lines+markers",
            name=f"Original Forecast ({model_name})",
            line=dict(color="#2563eb", width=2.8),
            marker=dict(size=5),
            hovertemplate="Hour %{x:02d}:00<br>Original: %{y:.0f} rentals<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=mod_preds,
            mode="lines+markers",
            name="What-If Modified Forecast",
            line=dict(color="#f59e0b", width=2.8, dash="dash"),
            marker=dict(size=6, symbol="diamond"),
            hovertemplate="Hour %{x:02d}:00<br>Modified: %{y:.0f} rentals<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(
            title="Hours",
            tickmode="array",
            tickvals=hours,
            ticktext=hour_labels,
            range=[-0.4, 23.4],
            showgrid=False,
        ),
        yaxis=dict(title="Predicted Bike Rentals", rangemode="tozero", gridcolor="#f1f5f9"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=45, r=20, t=24, b=85),
        height=410,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_model_comparison_accuracy(comp_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Validation MAE and Test MAE across all models."""
    df = comp_df.sort_values("val_mae", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Validation MAE (Nov 6 - Dec 3)",
            x=df["model_name"],
            y=df["val_mae"],
            marker_color="#93c5fd",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Test MAE (Dec 4 - Dec 31)",
            x=df["model_name"],
            y=df["test_mae"],
            marker_color="#2563eb",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="Model Accuracy Comparison (Hourly MAE — Lower is Better)", font=dict(color="#1e293b")),
        xaxis=dict(title="", tickangle=-30),
        yaxis=dict(title="Hourly MAE (bikes/hr)", gridcolor="#f1f5f9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=40, r=20, t=60, b=90),
        height=430,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_model_comparison_runtime(comp_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of 28-day rolling CPU runtime."""
    df = comp_df.sort_values("runtime_s", ascending=True)
    colors = ["#2563eb" if d == "SELECTED FINAL MODEL" else "#94a3b8" for d in df["selection_decision"]]
    fig = go.Figure(
        go.Bar(
            x=df["runtime_s"],
            y=df["model_name"],
            orientation="h",
            marker_color=colors,
            text=[f"{t:.2f}s" for t in df["runtime_s"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="28-Day Rolling Forecast CPU Runtime (Limit: 600s)", font=dict(color="#1e293b")),
        xaxis=dict(title="Elapsed CPU Time (seconds)", gridcolor="#f1f5f9"),
        yaxis=dict(title=""),
        margin=dict(l=20, r=50, t=45, b=35),
        height=400,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_hourly_errors(hourly_err_df: pd.DataFrame) -> go.Figure:
    """Plot hourly MAE and signed bias across 0..23 hours."""
    df = hourly_err_df.sort_values("hour")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["hour"], y=df["mae"], name="Hourly MAE", marker_color="#2563eb"))
    fig.add_trace(
        go.Scatter(
            x=df["hour"],
            y=df["bias"],
            name="Signed Bias (Pred - Actual)",
            mode="lines+markers",
            line=dict(color="#ef4444", width=2.5),
        )
    )
    fig.update_layout(
        title=dict(text="Test Error Profile by Hour of Day", font=dict(color="#1e293b")),
        xaxis=dict(title="Hour", tickmode="linear", dtick=1),
        yaxis=dict(title="Rentals / Hour", zeroline=True, gridcolor="#f1f5f9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=40, r=20, t=55, b=35),
        height=360,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_daily_errors(daily_err_df: pd.DataFrame) -> go.Figure:
    """Plot daily signed error across the 28-day test period."""
    df = daily_err_df.sort_values("forecast_date")
    colors = ["#f59e0b" if v > 0 else "#2563eb" for v in df["signed_daily_error"]]
    fig = go.Figure(
        go.Bar(
            x=df["forecast_date"],
            y=df["signed_daily_error"],
            marker_color=colors,
            hovertemplate="Date: %{x}<br>Signed Daily Error: %{y:+.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Daily Signed Error Across 28-Day Test Window (Positive = Overprediction)", font=dict(color="#1e293b")),
        xaxis=dict(title="Test Date", tickangle=-35),
        yaxis=dict(title="Predicted - Actual (daily rentals)", zeroline=True, gridcolor="#f1f5f9"),
        margin=dict(l=40, r=20, t=45, b=75),
        height=360,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def plot_shap_summary_bar(shap_imp_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of mean |SHAP| global feature importance."""
    df = shap_imp_df.head(15).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=df["mean_abs_shap"],
            y=df["human_feature"],
            orientation="h",
            marker_color="#2563eb",
            text=[f"{v:.1f}" for v in df["mean_abs_shap"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="Global TreeSHAP Attribution Magnitude (Mean |SHAP| — Association, Not Causation)", font=dict(color="#1e293b")),
        xaxis=dict(title="Mean |SHAP contribution| (bikes/hour)", gridcolor="#f1f5f9"),
        yaxis=dict(title=""),
        margin=dict(l=10, r=45, t=45, b=35),
        height=430,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig
