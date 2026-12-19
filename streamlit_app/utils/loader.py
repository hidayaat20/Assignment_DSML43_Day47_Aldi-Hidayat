"""Cached loaders, relative path resolution, CSV validation, and batch inference helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

# Cloud-safe relative paths derived strictly from __file__
UTILS_DIR = Path(__file__).resolve().parent
APP_DIR = UTILS_DIR.parent
REPO_ROOT = APP_DIR.parent
ARTIFACTS_DIR = APP_DIR / "artifacts"
ASSETS_DIR = APP_DIR / "assets"
MODELS_DIR = REPO_ROOT / "models"
CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"

NUMERIC_FEATURES = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
    "LotArea",
]
CATEGORICAL_FEATURES = [
    "Neighborhood",
    "KitchenQual",
    "ExterQual",
]
REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

VALID_QUALITY_GRADES = {"Ex", "Gd", "TA", "Fa", "Po"}
NUMERIC_BOUNDS: Dict[str, Tuple[float, float, bool]] = {
    # (min_val, max_val, must_be_strictly_positive)
    "OverallQual": (1.0, 10.0, True),
    "GrLivArea": (0.0, 20000.0, True),
    "GarageCars": (0.0, 10.0, False),
    "TotalBsmtSF": (0.0, 20000.0, False),
    "FullBath": (0.0, 10.0, False),
    "YearBuilt": (1800.0, 2030.0, True),
    "LotArea": (0.0, 500000.0, True),
}

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "gradient_boosting": {
        "label": "Gradient Boosting Regressor (Production Best)",
        "short_label": "Gradient Boosting",
        "path": MODELS_DIR / "model.joblib",
        "description": (
            "Best-performing production pipeline from MLflow tracking "
            "(RMSE $25,362.06 | R² 0.9161)."
        ),
    },
    "ridge": {
        "label": "Ridge Regression (Linear Baseline)",
        "short_label": "Ridge Regression",
        "path": ARTIFACTS_DIR / "models" / "ridge.joblib",
        "description": (
            "L2-regularized linear baseline with log1p target transformation "
            "(RMSE $29,042.42 | R² 0.8900)."
        ),
    },
    "random_forest": {
        "label": "Random Forest Regressor (Ensemble Candidate)",
        "short_label": "Random Forest",
        "path": ARTIFACTS_DIR / "models" / "random_forest.joblib",
        "description": (
            "Bagged 200-tree ensemble candidate with max_depth=15 "
            "(RMSE $29,987.50 | R² 0.8828)."
        ),
    },
}


def get_asset_path(filename: str) -> Path:
    """Return resolved path to an asset file inside streamlit_app/assets/."""
    return ASSETS_DIR / filename


@st.cache_data(show_spinner=False)
def load_app_config() -> Dict[str, Any]:
    """Load config/config.yaml in read-only mode."""
    if not CONFIG_PATH.is_file():
        return {
            "features": {
                "numeric": NUMERIC_FEATURES,
                "categorical": CATEGORICAL_FEATURES,
            },
            "monitoring": {"drift_z_score_threshold": 3.0},
        }
    with CONFIG_PATH.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


@st.cache_data(show_spinner=False)
def load_artifact_json(filename: str) -> Dict[str, Any]:
    """Load a precomputed JSON artifact from streamlit_app/artifacts/."""
    target = ARTIFACTS_DIR / filename
    if not target.is_file():
        raise FileNotFoundError(
            f"Artifact '{filename}' was not found at '{target}'. "
            "Run 'python streamlit_app/prepare_artifacts.py' first."
        )
    with target.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data(show_spinner=False)
def load_model_metadata() -> Dict[str, Any]:
    """Load models/model_meta.json in read-only mode."""
    target = MODELS_DIR / "model_meta.json"
    if not target.is_file():
        return {}
    with target.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data(show_spinner=False)
def load_reference_stats() -> Dict[str, Any]:
    """Load models/reference_stats.json in read-only mode."""
    target = MODELS_DIR / "reference_stats.json"
    if not target.is_file():
        return {}
    with target.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data(show_spinner=False)
def load_eda_sample() -> pd.DataFrame:
    """Load lightweight stratified EDA sample CSV from streamlit_app/artifacts/."""
    target = ARTIFACTS_DIR / "eda_sample.csv"
    if not target.is_file():
        raise FileNotFoundError(f"EDA sample file not found at: {target}")
    return pd.read_csv(target)


@st.cache_data(show_spinner=False)
def load_sample_inference_df() -> pd.DataFrame:
    """Load 10-row sample inference CSV (without SalePrice)."""
    target = ARTIFACTS_DIR / "sample_inference.csv"
    if not target.is_file():
        raise FileNotFoundError(f"sample_inference.csv not found at: {target}")
    return pd.read_csv(target)


@st.cache_data(show_spinner=False)
def load_sample_inference_bytes() -> bytes:
    """Return raw UTF-8 bytes of sample_inference.csv for download buttons."""
    target = ARTIFACTS_DIR / "sample_inference.csv"
    if not target.is_file():
        return b""
    return target.read_bytes()


def get_available_models() -> Dict[str, Dict[str, Any]]:
    """Return trained models whose .joblib artifact exists on disk."""
    available: Dict[str, Dict[str, Any]] = {}
    for key, info in MODEL_REGISTRY.items():
        if Path(info["path"]).is_file():
            available[key] = info
    return available


@st.cache_resource(show_spinner="Loading trained machine learning pipeline...")
def load_trained_model(model_key: str) -> Any:
    """Load a trained scikit-learn Pipeline using @st.cache_resource."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: '{model_key}'.")
    model_path = Path(MODEL_REGISTRY[model_key]["path"])
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact '{model_path.name}' not found at '{model_path}'."
        )
    return joblib.load(model_path)


def validate_inference_dataframe(
    df: pd.DataFrame,
    reference_stats: Optional[Dict[str, Any]] = None,
    drift_z_threshold: float = 3.0,
) -> Tuple[bool, List[str], List[str], Optional[pd.DataFrame]]:
    """Validate uploaded CSV DataFrame against the 10-feature production schema.

    Returns:
        (is_valid, errors, warnings, cleaned_feature_df)
    """
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or df.empty:
        errors.append("The uploaded CSV is empty or contains no rows to predict.")
        return False, errors, warnings, None

    working_df = df.copy()
    working_df.columns = [str(c).strip() for c in working_df.columns]

    missing_cols = [col for col in REQUIRED_FEATURES if col not in working_df.columns]
    if missing_cols:
        errors.append(
            "Missing required columns in CSV: "
            f"**{', '.join(missing_cols)}**. "
            "Download the **Sample CSV** to inspect the exact 10-column schema."
        )
        return False, errors, warnings, None

    extra_cols = [col for col in working_df.columns if col not in REQUIRED_FEATURES]
    if extra_cols:
        warnings.append(
            f"Detected {len(extra_cols)} extra column(s) ({', '.join(extra_cols[:5])}"
            f"{'...' if len(extra_cols) > 5 else ''}). "
            "Extra columns are ignored during inference and preserved in the output table."
        )

    cleaned = working_df[REQUIRED_FEATURES].copy()

    # Validate numeric columns
    for col in NUMERIC_FEATURES:
        raw_series = cleaned[col]
        if raw_series.isna().any():
            na_count = int(raw_series.isna().sum())
            errors.append(
                f"Numeric column **{col}** contains {na_count} missing value(s). "
                "Please fill all required feature values before running predictions."
            )
            continue

        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        if numeric_series.isna().any():
            bad_rows = (numeric_series[numeric_series.isna()].index + 1).tolist()[:5]
            errors.append(
                f"Numeric column **{col}** contains non-numeric values at row(s): {bad_rows}."
            )
            continue

        if not np.isfinite(numeric_series.to_numpy(dtype=float)).all():
            errors.append(f"Numeric column **{col}** contains non-finite values (NaN/Inf).")
            continue

        min_v, max_v, strictly_pos = NUMERIC_BOUNDS[col]
        if strictly_pos:
            out_of_range = (numeric_series <= min_v) | (numeric_series > max_v)
            range_desc = f"> {min_v:g} to {max_v:g}"
        else:
            out_of_range = (numeric_series < min_v) | (numeric_series > max_v)
            range_desc = f"{min_v:g} to {max_v:g}"

        if out_of_range.any():
            bad_rows = (numeric_series[out_of_range].index + 1).tolist()[:5]
            errors.append(
                f"Values in **{col}** fall outside the valid range ({range_desc}) "
                f"at row(s): {bad_rows}."
            )
            continue

        cleaned[col] = numeric_series.astype(float)

    # Validate categorical columns
    for col in CATEGORICAL_FEATURES:
        raw_series = cleaned[col]
        if raw_series.isna().any():
            na_count = int(raw_series.isna().sum())
            errors.append(f"Categorical column **{col}** contains {na_count} missing value(s).")
            continue

        str_series = raw_series.astype(str).str.strip()
        if (str_series == "").any():
            errors.append(f"Categorical column **{col}** contains blank strings.")
            continue

        if col == "Neighborhood":
            if str_series.str.isdigit().any():
                errors.append(
                    "Column **Neighborhood** must contain valid neighborhood codes "
                    "(e.g., `CollgCr`, `NAmes`), not purely numeric strings."
                )
        else:
            invalid_grades = sorted(set(str_series.unique()) - VALID_QUALITY_GRADES)
            if invalid_grades:
                errors.append(
                    f"Column **{col}** contains unsupported quality grade(s): {invalid_grades}. "
                    f"Allowed values: {', '.join(sorted(VALID_QUALITY_GRADES))}."
                )

        cleaned[col] = str_series

    if errors:
        return False, errors, warnings, None

    # Soft data-drift checks aligned with production MLOps monitoring
    if reference_stats:
        num_ref = reference_stats.get("numeric", {})
        drift_hits: List[str] = []
        for col, st_info in num_ref.items():
            if col not in cleaned.columns:
                continue
            std_v = float(st_info.get("std", 0.0))
            mean_v = float(st_info.get("mean", 0.0))
            if std_v > 1e-9:
                z_scores = np.abs((cleaned[col].to_numpy(dtype=float) - mean_v) / std_v)
                n_drift = int((z_scores > drift_z_threshold).sum())
                if n_drift > 0:
                    drift_hits.append(f"`{col}` ({n_drift} row(s), z > {drift_z_threshold:.1f})")

        cat_ref = reference_stats.get("categorical", {})
        for col, st_info in cat_ref.items():
            if col not in cleaned.columns:
                continue
            known = set(st_info.get("known_categories", []))
            unseen = sorted(set(cleaned[col].unique()) - known)
            if unseen:
                drift_hits.append(f"`{col}` unseen category: {', '.join(unseen[:3])}")

        if drift_hits:
            warnings.append(
                "Potential **Data Drift** detected relative to the training distribution: "
                + "; ".join(drift_hits)
                + ". Inference still proceeds safely via `handle_unknown='ignore'`."
            )

    return True, errors, warnings, cleaned


def _assign_price_segment(price: float) -> str:
    if price < 130_000:
        return "Budget (< $130K)"
    if price < 200_000:
        return "Mid-Range ($130K-$200K)"
    if price < 300_000:
        return "Upper-Mid ($200K-$300K)"
    return "Luxury (> $300K)"


def run_batch_prediction(
    original_df: pd.DataFrame,
    cleaned_features_df: pd.DataFrame,
    model_key: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run batch inference using the cached trained model pipeline."""
    model = load_trained_model(model_key)

    start = time.perf_counter()
    raw_preds = model.predict(cleaned_features_df[REQUIRED_FEATURES])
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    preds = np.clip(np.asarray(raw_preds, dtype=float), a_min=0.0, a_max=None)
    rounded_preds = np.round(preds, 2)

    result_df = original_df.copy()
    result_df["Predicted_SalePrice"] = rounded_preds
    result_df["Price_Segment"] = [_assign_price_segment(p) for p in rounded_preds]

    summary = {
        "model_key": model_key,
        "model_label": MODEL_REGISTRY[model_key]["label"],
        "row_count": int(len(result_df)),
        "mean_price": round(float(np.mean(rounded_preds)), 2),
        "median_price": round(float(np.median(rounded_preds)), 2),
        "min_price": round(float(np.min(rounded_preds)), 2),
        "max_price": round(float(np.max(rounded_preds)), 2),
        "std_price": round(float(np.std(rounded_preds)), 2) if len(rounded_preds) > 1 else 0.0,
        "total_portfolio_value": round(float(np.sum(rounded_preds)), 2),
        "latency_ms": latency_ms,
    }
    return result_df, summary
