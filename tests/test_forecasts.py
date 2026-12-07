"""Tests for rolling 24h forecast grid, conformal intervals, runtime, and UI imports."""

import json
import pandas as pd
from src.config import resolve_path


def test_forecasts_grid_672_slots_and_missing_actuals():
    f_path = resolve_path("results/forecasts.csv")
    assert f_path.exists(), "Run pipeline first to generate results/forecasts.csv"
    df = pd.read_csv(f_path)

    models = df["model_name"].unique()
    assert len(models) >= 3
    for m in models:
        sub = df[df["model_name"] == m]
        assert len(sub) == 672, f"{m} has {len(sub)} slots, expected 672"
        per_day = sub.groupby("forecast_date")["hour"].count()
        assert (per_day == 24).all()

        # Verify missing test timestamps are preserved as NaN actuals
        missing = sub[~sub["is_observed"]]
        assert len(missing) == 2
        assert missing["actual"].isna().all()
        assert missing["predicted"].notna().all()


def test_conformal_intervals_legitimate_and_finite():
    df = pd.read_csv(resolve_path("results/forecasts.csv"))
    assert "pi_lower" in df.columns and "pi_upper" in df.columns
    assert df["pi_lower"].notna().all()
    assert df["pi_upper"].notna().all()
    assert (df["pi_lower"] >= 0.0).all()
    assert (df["pi_upper"] >= df["predicted"] - 1e-6).all()
    assert (df["pi_lower"] <= df["predicted"] + 1e-6).all()


def test_cpu_runtime_measured_and_under_10_minutes():
    with open(resolve_path("results/evaluation_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    rt = metrics["runtime_summary"]
    assert rt["total_test_pipeline_s"] > 0
    assert rt["total_test_pipeline_s"] < 600.0
    assert rt["within_cpu_limit"] is True


def test_streamlit_modules_import_cleanly():
    import app.components.charts  # noqa: F401
    import app.pages.operations  # noqa: F401
    import app.pages.technical_lab  # noqa: F401
    assert hasattr(app.pages.operations, "render_operations_dashboard")
    assert hasattr(app.pages.technical_lab, "render_technical_lab")
