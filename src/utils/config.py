"""Dynamic YAML configuration loader using relative project paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def get_project_root() -> Path:
    """Resolve the repository root dynamically without hardcoded local paths."""
    return Path(__file__).resolve().parents[2]


def resolve_path(relative_or_env_path: str | Path) -> Path:
    """Resolve a relative path against the project root.

    If the provided path is already absolute (e.g., from an environment variable
    or a temporary directory during testing), it is returned as-is.
    """
    path = Path(relative_or_env_path)
    if path.is_absolute():
        return path
    return get_project_root() / path


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration with optional environment variable overrides."""
    target_path = config_path or os.getenv("CONFIG_PATH", "config/config.yaml")
    resolved = resolve_path(target_path)

    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found at relative path: {target_path}")

    with resolved.open("r", encoding="utf-8") as fp:
        config: Dict[str, Any] = yaml.safe_load(fp) or {}

    # Apply environment overrides for containerized / runtime flexibility
    if os.getenv("MLFLOW_TRACKING_URI"):
        config.setdefault("mlflow", {})["tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]
    if os.getenv("MODEL_PATH"):
        config.setdefault("artifacts", {})["model_path"] = os.environ["MODEL_PATH"]
    if os.getenv("LOG_LEVEL"):
        config.setdefault("logging", {})["level"] = os.environ["LOG_LEVEL"]

    return config


def get_selected_features(config: Dict[str, Any]) -> List[str]:
    """Return ordered list of numeric + categorical features from config."""
    features_cfg = config.get("features", {})
    numeric = list(features_cfg.get("numeric", []))
    categorical = list(features_cfg.get("categorical", []))
    return numeric + categorical
