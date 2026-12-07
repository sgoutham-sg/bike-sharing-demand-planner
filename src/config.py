"""Configuration loader and path helpers."""

from pathlib import Path
import re
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML configuration relative to project root."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def estimator_bundle_path(model_name: str) -> Path:
    """Return path to per-model persisted origin estimators."""
    safe = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return PROJECT_ROOT / "models" / "selected_model" / f"estimators_{safe}.joblib"
