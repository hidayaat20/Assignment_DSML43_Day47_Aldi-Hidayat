"""Regression model factory, evaluation metrics, and serialization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.utils.config import resolve_path


SUPPORTED_MODELS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def build_regressor(
    model_name: str,
    model_params: Optional[Dict[str, Any]] = None,
    use_log_target: bool = True,
) -> Any:
    """Instantiate a regression estimator optionally wrapped in log1p/expm1 target transform."""
    key = model_name.lower()
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Supported models: {sorted(SUPPORTED_MODELS)}"
        )

    estimator_cls = SUPPORTED_MODELS[key]
    params = dict(model_params or {})
    estimator = estimator_cls(**params)

    if use_log_target:
        return TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return estimator


def build_model_pipeline(
    preprocessor: ColumnTransformer,
    model_name: str = "random_forest",
    model_params: Optional[Dict[str, Any]] = None,
    use_log_target: bool = True,
) -> Pipeline:
    """Build end-to-end scikit-learn Pipeline combining preprocessor and regressor."""
    regressor = build_regressor(
        model_name=model_name,
        model_params=model_params,
        use_log_target=use_log_target,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, R2, and RMSLE for house price regression."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    clipped_true = np.clip(y_true_arr, a_min=0.0, a_max=None)
    clipped_pred = np.clip(y_pred_arr, a_min=0.0, a_max=None)
    rmsle = float(
        np.sqrt(mean_squared_error(np.log1p(clipped_true), np.log1p(clipped_pred)))
    )

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "rmsle": round(rmsle, 4),
    }


def save_model(pipeline: Pipeline, relative_path: str | Path = "models/model.joblib") -> Path:
    """Persist trained scikit-learn Pipeline using joblib at a relative project path."""
    target = resolve_path(relative_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, target)
    return target


def load_model(relative_path: str | Path = "models/model.joblib") -> Pipeline:
    """Load persisted scikit-learn Pipeline from a relative project path."""
    target = resolve_path(relative_path)
    if not target.is_file():
        raise FileNotFoundError(f"Model artifact not found at: {relative_path}")
    return joblib.load(target)
