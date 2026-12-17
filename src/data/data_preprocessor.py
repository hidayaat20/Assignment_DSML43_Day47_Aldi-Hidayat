"""Preprocessing pipeline (ColumnTransformer) and dataset splitting utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.config import get_selected_features, load_config
from src.utils.logger import get_logger, log_preprocessing_event


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical features.

    - Numeric: median imputation -> standard scaling
    - Categorical: most-frequent imputation -> one-hot encoding (ignoring unknown categories)
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def compute_reference_stats(
    X_train: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
) -> Dict[str, Any]:
    """Compute reference feature distributions from training data for drift monitoring."""
    numeric_stats: Dict[str, Dict[str, float]] = {}
    for col in numeric_features:
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        std_val = float(series.std(ddof=0)) if len(series) > 1 else 0.0
        numeric_stats[col] = {
            "mean": float(series.mean()) if len(series) else 0.0,
            "std": std_val if std_val > 1e-9 else 1.0,
            "min": float(series.min()) if len(series) else 0.0,
            "max": float(series.max()) if len(series) else 0.0,
            "median": float(series.median()) if len(series) else 0.0,
        }

    categorical_stats: Dict[str, Dict[str, Any]] = {}
    for col in categorical_features:
        series = X_train[col].dropna().astype(str)
        value_counts = series.value_counts(normalize=True).to_dict()
        categorical_stats[col] = {
            "known_categories": sorted(series.unique().tolist()),
            "top_category": series.mode().iloc[0] if not series.empty else "",
            "frequencies": {str(k): round(float(v), 4) for k, v in value_counts.items()},
        }

    return {
        "numeric": numeric_stats,
        "categorical": categorical_stats,
        "sample_size": int(len(X_train)),
    }


def prepare_train_val_data(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
    """Select configured features, clean target, split train/validation, and log stats."""
    cfg = config or load_config()
    logger = get_logger(
        __name__,
        log_file=cfg.get("logging", {}).get("log_file", "logs/app.log"),
        level=cfg.get("logging", {}).get("level", "INFO"),
    )

    numeric_features = list(cfg["features"]["numeric"])
    categorical_features = list(cfg["features"]["categorical"])
    selected_features = get_selected_features(cfg)
    target_col = cfg["data"]["target_column"]
    test_size = float(cfg["data"].get("test_size", 0.2))
    random_state = int(cfg["data"].get("random_state", 42))

    # Drop rows with missing or non-positive target
    clean_df = df.dropna(subset=[target_col]).copy()
    clean_df = clean_df[clean_df[target_col] > 0].reset_index(drop=True)

    X = clean_df[selected_features].copy()
    for num_col in numeric_features:
        X[num_col] = pd.to_numeric(X[num_col], errors="coerce").astype(float)
    y = clean_df[target_col].astype(float).copy()

    missing_summary = {
        col: int(X[col].isna().sum())
        for col in selected_features
        if int(X[col].isna().sum()) > 0
    }

    log_preprocessing_event(
        logger,
        stage="feature_selection_and_missing_check",
        message="Selected configured features and audited missing values.",
        metadata={
            "num_features": len(selected_features),
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "total_rows": int(len(X)),
            "missing_counts": missing_summary,
        },
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    ref_stats = compute_reference_stats(X_train, numeric_features, categorical_features)

    log_preprocessing_event(
        logger,
        stage="train_val_split_complete",
        message="Completed train/validation split and computed drift reference statistics.",
        metadata={
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_size": test_size,
            "target_mean_train": round(float(np.mean(y_train)), 2),
            "target_std_train": round(float(np.std(y_train)), 2),
        },
    )

    return X_train, X_val, y_train, y_val, ref_stats
