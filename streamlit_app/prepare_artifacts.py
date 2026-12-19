"""Generate lightweight, Git-friendly artifacts for the Streamlit portfolio app.

This script prepares precomputed analytics and sample files inside
``streamlit_app/artifacts/`` so the Streamlit application runs out-of-the-box on
Streamlit Community Cloud without requiring ``data/train.csv`` or retraining at
runtime.

Important guarantees:
    - NEVER modifies or overwrites existing MLOps files (``src/``, ``tests/``,
      ``models/``, ``config/``, ``Dockerfile``, ``docker-compose.yml``).
    - Reads ``config/config.yaml`` and existing artifacts under ``models/`` in
      read-only mode.
    - Writes exclusively to ``streamlit_app/artifacts/``.

Usage:
    # 1. Preferred: using real Kaggle Ames Housing train.csv (in data/train.csv)
    python streamlit_app/prepare_artifacts.py

    # 2. Using a custom path to train.csv (without copying it into data/)
    python streamlit_app/prepare_artifacts.py --data-path "path/to/train.csv"

    # 3. Fallback when train.csv is unavailable (calibrates from models/ artifacts)
    python streamlit_app/prepare_artifacts.py --fallback-synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.schemas import PredictionRequest
from src.data.data_loader import validate_dataset_columns
from src.data.data_preprocessor import build_preprocessor, prepare_train_val_data
from src.models.model import build_model_pipeline, evaluate_regression, load_model
from src.utils.config import get_selected_features, load_config, resolve_path

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"
INT_FEATURES = ("OverallQual", "GarageCars", "FullBath", "YearBuilt")
FLOAT_FEATURES = ("GrLivArea", "TotalBsmtSF", "LotArea")

MODEL_DISPLAY_NAMES = {
    "ridge": "Ridge Regression",
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
}


# ---------------------------------------------------------------------------
# I/O Helpers (read-only for repo artifacts, write-only to streamlit_app/artifacts)
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _write_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)


def _format_feature_row(row: Dict[str, Any], selected_features: List[str]) -> Dict[str, Any]:
    """Cast feature values to strict schema-compatible Python types."""
    formatted: Dict[str, Any] = {}
    for col in selected_features:
        val = row[col]
        if col in INT_FEATURES:
            formatted[col] = int(round(float(val)))
        elif col in FLOAT_FEATURES:
            formatted[col] = round(float(val), 1)
        else:
            formatted[col] = str(val).strip()
    return formatted


# ---------------------------------------------------------------------------
# Dataset Loading & Reference-Calibrated Fallback
# ---------------------------------------------------------------------------
def _generate_reference_calibrated_dataset(
    cfg: Dict[str, Any],
    prod_model: Any,
    ref_stats: Dict[str, Any],
    model_meta: Dict[str, Any],
    n_samples: int = 1168,
    random_state: int = 42,
) -> pd.DataFrame:
    """Synthesize a realistic fallback dataset from models/ artifacts when train.csv is absent.

    Uses ``models/reference_stats.json`` distributions and ``models/model.joblib``
    as the price-generating function with calibrated log-space noise so that
    model comparison, learning curves, and EDA visualizations remain coherent.
    """
    rng = np.random.default_rng(random_state)
    num_stats = ref_stats.get("numeric", {})
    cat_stats = ref_stats.get("categorical", {})

    # Latent property quality factor to preserve realistic inter-feature correlations
    latent = rng.normal(0.0, 1.0, size=n_samples)

    def _draw_numeric(col: str, corr: float, is_int: bool = False) -> np.ndarray:
        st = num_stats[col]
        z = corr * latent + np.sqrt(max(1.0 - corr**2, 0.05)) * rng.normal(0.0, 1.0, size=n_samples)
        if col in {"GrLivArea", "LotArea", "TotalBsmtSF"}:
            # Right-skewed positive real estate measurements
            median_val = max(float(st["median"]), 1.0)
            sigma = 0.34 if col == "GrLivArea" else (0.42 if col == "LotArea" else 0.40)
            raw = median_val * np.exp(sigma * z)
            if col == "TotalBsmtSF":
                zero_mask = rng.random(n_samples) < 0.025
                raw = np.where(zero_mask, 0.0, raw)
        else:
            raw = float(st["mean"]) + float(st["std"]) * z
        clipped = np.clip(raw, float(st["min"]), float(st["max"]))
        if is_int:
            return np.rint(clipped).astype(int)
        return np.round(clipped, 1)

    overall_qual = _draw_numeric("OverallQual", corr=0.88, is_int=True)
    gr_liv_area = _draw_numeric("GrLivArea", corr=0.72, is_int=False)
    garage_cars = _draw_numeric("GarageCars", corr=0.68, is_int=True)
    total_bsmt_sf = _draw_numeric("TotalBsmtSF", corr=0.62, is_int=False)
    full_bath = _draw_numeric("FullBath", corr=0.60, is_int=True)
    year_built = _draw_numeric("YearBuilt", corr=0.62, is_int=True)
    lot_area = _draw_numeric("LotArea", corr=0.35, is_int=False)

    # Categorical features weighted by reference_stats frequencies + quality alignment
    nb_freqs = cat_stats.get("Neighborhood", {}).get("frequencies", {"NAmes": 1.0})
    nb_names = list(nb_freqs.keys())
    nb_probs = np.array(list(nb_freqs.values()), dtype=float)
    nb_probs = nb_probs / nb_probs.sum()
    neighborhoods = rng.choice(nb_names, size=n_samples, p=nb_probs)

    def _draw_quality_grade(col: str, qual_arr: np.ndarray) -> np.ndarray:
        # Map OverallQual smoothly into Ex / Gd / TA / Fa while honoring real grades
        grades: List[str] = []
        known = cat_stats.get(col, {}).get("known_categories", ["Ex", "Gd", "TA", "Fa"])
        for q in qual_arr:
            score = q + rng.normal(0.0, 0.9)
            if score >= 8.3 and "Ex" in known:
                grades.append("Ex")
            elif score >= 6.4 and "Gd" in known:
                grades.append("Gd")
            elif score >= 4.0 and "TA" in known:
                grades.append("TA")
            elif "Fa" in known:
                grades.append("Fa")
            else:
                grades.append(known[0])
        return np.array(grades, dtype=object)

    kitchen_qual = _draw_quality_grade("KitchenQual", overall_qual)
    exter_qual = _draw_quality_grade("ExterQual", overall_qual)

    selected_features = get_selected_features(cfg)
    X_syn = pd.DataFrame(
        {
            "OverallQual": overall_qual,
            "GrLivArea": gr_liv_area,
            "GarageCars": garage_cars,
            "TotalBsmtSF": total_bsmt_sf,
            "FullBath": full_bath,
            "YearBuilt": year_built,
            "LotArea": lot_area,
            "Neighborhood": neighborhoods,
            "KitchenQual": kitchen_qual,
            "ExterQual": exter_qual,
        },
        columns=selected_features,
    )

    # Predict baseline SalePrice via read-only production model + calibrated log noise
    base_pred = np.asarray(prod_model.predict(X_syn), dtype=float)
    target_rmsle = float(model_meta.get("metrics", {}).get("rmsle", 0.145))
    noisy_log_price = np.log1p(np.clip(base_pred, 35000.0, None)) + rng.normal(
        0.0, target_rmsle * 0.95, size=n_samples
    )
    sale_price = np.round(np.clip(np.expm1(noisy_log_price), 34900.0, 755000.0), 0)

    df_syn = X_syn.copy()
    df_syn[cfg["data"]["target_column"]] = sale_price
    return df_syn


def load_source_dataframe(
    cfg: Dict[str, Any],
    data_path: Optional[str],
    fallback_synthetic: bool,
    prod_model: Any,
    ref_stats: Dict[str, Any],
    model_meta: Dict[str, Any],
) -> Tuple[pd.DataFrame, str]:
    """Load training DataFrame from real CSV or optional synthetic fallback."""
    default_csv = resolve_path(cfg["data"].get("local_fallback_path", "data/train.csv"))
    candidate_csv = Path(data_path).expanduser().resolve() if data_path else default_csv

    if candidate_csv.is_file():
        df = pd.read_csv(candidate_csv)
        validate_dataset_columns(df, cfg)
        source_label = (
            f"custom_csv:{candidate_csv.name}"
            if data_path
            else "local_train_csv"
        )
        return df, source_label

    if fallback_synthetic:
        sample_size = int(ref_stats.get("sample_size", 1168))
        df_syn = _generate_reference_calibrated_dataset(
            cfg=cfg,
            prod_model=prod_model,
            ref_stats=ref_stats,
            model_meta=model_meta,
            n_samples=max(sample_size, 1000),
            random_state=int(cfg["data"].get("random_state", 42)),
        )
        return df_syn, "synthetic_from_reference_stats"

    worktree_data_dir = resolve_path("data")
    raise FileNotFoundError(
        f"Dataset CSV not found at: {candidate_csv}\n"
        f"Options to proceed:\n"
        f"  1. Copy Kaggle's 'train.csv' into the data directory:\n"
        f"     {worktree_data_dir}\n"
        f"  2. Or pass the CSV path directly:\n"
        f"     python streamlit_app/prepare_artifacts.py --data-path \"<PATH_TO_TRAIN_CSV>\"\n"
        f"  3. Or run synthetic fallback calibrated from existing models/ artifacts:\n"
        f"     python streamlit_app/prepare_artifacts.py --fallback-synthetic"
    )


# ---------------------------------------------------------------------------
# Artifact Builders
# ---------------------------------------------------------------------------
def build_model_comparison_artifact(
    cfg: Dict[str, Any],
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    model_meta: Dict[str, Any],
    data_source: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train and evaluate Ridge, Random Forest, and Gradient Boosting in-memory."""
    numeric_features = list(cfg["features"]["numeric"])
    categorical_features = list(cfg["features"]["categorical"])
    training_cfg = cfg["training"]
    use_log_target = bool(training_cfg.get("use_log_target", True))
    models_cfg: Dict[str, Dict[str, Any]] = training_cfg.get("models", {})
    prod_best = str(model_meta.get("best_model_name", "gradient_boosting"))

    fitted_pipelines: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []
    val_predictions: Dict[str, np.ndarray] = {}

    for model_name, model_params in models_cfg.items():
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipeline = build_model_pipeline(
            preprocessor=preprocessor,
            model_name=model_name,
            model_params=model_params,
            use_log_target=use_log_target,
        )

        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_duration_sec = round(time.perf_counter() - start, 3)

        y_train_pred = pipeline.predict(X_train)
        y_val_pred = pipeline.predict(X_val)

        train_metrics = evaluate_regression(y_train.to_numpy(), y_train_pred)
        val_metrics = evaluate_regression(y_val.to_numpy(), y_val_pred)

        fitted_pipelines[model_name] = pipeline
        val_predictions[model_name] = np.asarray(y_val_pred, dtype=float)

        comparison_rows.append(
            {
                "model_key": model_name,
                "model_label": MODEL_DISPLAY_NAMES.get(model_name, model_name),
                "is_production_model": model_name == prod_best,
                "use_log_target": use_log_target,
                "train_duration_sec": train_duration_sec,
                "hyperparameters": dict(model_params or {}),
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
            }
        )

    # Sort by lowest validation RMSE
    comparison_rows.sort(key=lambda r: r["val_metrics"]["rmse"])
    best_eval_key = comparison_rows[0]["model_key"]

    # Validation diagnostics (Actual vs Predicted + Residuals) for ALL candidate models
    y_true_arr = y_val.to_numpy(dtype=float)
    nb_list = X_val["Neighborhood"].astype(str).tolist()
    oq_list = X_val["OverallQual"].tolist()

    diagnostics_by_model: Dict[str, Any] = {}
    for model_key, y_pred_arr in val_predictions.items():
        residuals = y_true_arr - y_pred_arr
        abs_pct_err = np.abs(residuals) / np.clip(y_true_arr, 1.0, None) * 100.0
        diagnostics_by_model[model_key] = {
            "model_key": model_key,
            "model_label": MODEL_DISPLAY_NAMES.get(model_key, model_key),
            "residual_summary": {
                "mean": round(float(np.mean(residuals)), 2),
                "std": round(float(np.std(residuals)), 2),
                "median": round(float(np.median(residuals)), 2),
                "p05": round(float(np.percentile(residuals, 5)), 2),
                "p95": round(float(np.percentile(residuals, 95)), 2),
                "median_abs_pct_error": round(float(np.median(abs_pct_err)), 2),
            },
            "validation_points": [
                {
                    "actual": round(float(a), 2),
                    "predicted": round(float(p), 2),
                    "residual": round(float(r), 2),
                    "abs_pct_error": round(float(ape), 2),
                    "neighborhood": nb,
                    "overall_qual": int(round(float(oq))),
                }
                for a, p, r, ape, nb, oq in zip(
                    y_true_arr,
                    y_pred_arr,
                    residuals,
                    abs_pct_err,
                    nb_list,
                    oq_list,
                )
            ],
        }

    target_key = prod_best if prod_best in diagnostics_by_model else best_eval_key

    artifact = {
        "data_source": data_source,
        "primary_metric": training_cfg.get("primary_metric", "rmse"),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "production_model_meta": {
            "best_model_name": prod_best,
            "mlflow_run_id": model_meta.get("mlflow_run_id", ""),
            "trained_at_utc": model_meta.get("trained_at_utc", ""),
            "metrics": model_meta.get("metrics", {}),
        },
        "models": comparison_rows,
        "best_model_diagnostics": diagnostics_by_model[target_key],
        "diagnostics_by_model": diagnostics_by_model,
    }
    return artifact, fitted_pipelines


def build_learning_curves_artifact(
    cfg: Dict[str, Any],
    X_all: pd.DataFrame,
    y_all: pd.Series,
    data_source: str,
    cv_folds: int = 5,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """Compute 5-fold CV learning curves (RMSE and R2) for all 3 candidate models."""
    numeric_features = list(cfg["features"]["numeric"])
    categorical_features = list(cfg["features"]["categorical"])
    training_cfg = cfg["training"]
    use_log_target = bool(training_cfg.get("use_log_target", True))
    models_cfg: Dict[str, Dict[str, Any]] = training_cfg.get("models", {})
    train_fractions = np.linspace(0.2, 1.0, 5)

    curves: Dict[str, Any] = {}
    for model_name, model_params in models_cfg.items():
        # Keep RandomForest single-threaded inside CV loop for stability on Windows
        params = dict(model_params or {})
        if "n_jobs" in params:
            params["n_jobs"] = 1

        preprocessor_rmse = build_preprocessor(numeric_features, categorical_features)
        pipe_rmse = build_model_pipeline(
            preprocessor=preprocessor_rmse,
            model_name=model_name,
            model_params=params,
            use_log_target=use_log_target,
        )
        train_sizes, train_neg_rmse, val_neg_rmse = learning_curve(
            estimator=pipe_rmse,
            X=X_all,
            y=y_all,
            cv=cv_folds,
            train_sizes=train_fractions,
            scoring="neg_root_mean_squared_error",
            n_jobs=n_jobs,
            shuffle=True,
            random_state=int(cfg["data"].get("random_state", 42)),
        )

        preprocessor_r2 = build_preprocessor(numeric_features, categorical_features)
        pipe_r2 = build_model_pipeline(
            preprocessor=preprocessor_r2,
            model_name=model_name,
            model_params=params,
            use_log_target=use_log_target,
        )
        _, train_r2, val_r2 = learning_curve(
            estimator=pipe_r2,
            X=X_all,
            y=y_all,
            cv=cv_folds,
            train_sizes=train_fractions,
            scoring="r2",
            n_jobs=n_jobs,
            shuffle=True,
            random_state=int(cfg["data"].get("random_state", 42)),
        )

        train_rmse = -train_neg_rmse
        val_rmse = -val_neg_rmse

        curves[model_name] = {
            "model_key": model_name,
            "model_label": MODEL_DISPLAY_NAMES.get(model_name, model_name),
            "train_sizes": [int(s) for s in train_sizes],
            "train_rmse_mean": [round(float(v), 2) for v in np.mean(train_rmse, axis=1)],
            "train_rmse_std": [round(float(v), 2) for v in np.std(train_rmse, axis=1)],
            "val_rmse_mean": [round(float(v), 2) for v in np.mean(val_rmse, axis=1)],
            "val_rmse_std": [round(float(v), 2) for v in np.std(val_rmse, axis=1)],
            "train_r2_mean": [round(float(v), 4) for v in np.mean(train_r2, axis=1)],
            "train_r2_std": [round(float(v), 4) for v in np.std(train_r2, axis=1)],
            "val_r2_mean": [round(float(v), 4) for v in np.mean(val_r2, axis=1)],
            "val_r2_std": [round(float(v), 4) for v in np.std(val_r2, axis=1)],
        }

    return {
        "data_source": data_source,
        "cv_folds": cv_folds,
        "total_samples": int(len(X_all)),
        "curves": curves,
    }


def _map_encoded_to_original(
    encoded_name: str,
    numeric_features: List[str],
    categorical_features: List[str],
) -> str:
    if encoded_name in numeric_features:
        return encoded_name
    for cat_col in categorical_features:
        if encoded_name.startswith(f"{cat_col}_"):
            return cat_col
    return encoded_name


def _extract_pipeline_importance(
    pipeline: Any,
    numeric_features: List[str],
    categorical_features: List[str],
    selected_features: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Extract normalized grouped & encoded feature importances for tree or linear pipelines."""
    preprocessor = pipeline.named_steps["preprocessor"]
    reg_step = pipeline.named_steps["regressor"]
    inner_est = getattr(reg_step, "regressor_", reg_step)
    encoded_names = [str(n) for n in preprocessor.get_feature_names_out()]

    if hasattr(inner_est, "feature_importances_"):
        raw_scores = np.asarray(inner_est.feature_importances_, dtype=float)
        method = "tree_impurity"
    elif hasattr(inner_est, "coef_"):
        raw_scores = np.abs(np.asarray(inner_est.coef_, dtype=float).ravel())
        method = "abs_linear_coef"
    else:
        raw_scores = np.zeros(len(encoded_names), dtype=float)
        method = "unavailable"

    total = float(raw_scores.sum())
    norm_scores = raw_scores / total if total > 0 else raw_scores

    grouped_map: Dict[str, float] = {col: 0.0 for col in selected_features}
    encoded_rows: List[Dict[str, Any]] = []
    for enc_name, imp in zip(encoded_names, norm_scores):
        orig = _map_encoded_to_original(enc_name, numeric_features, categorical_features)
        grouped_map[orig] = grouped_map.get(orig, 0.0) + float(imp)
        encoded_rows.append(
            {
                "encoded_feature": enc_name,
                "original_feature": orig,
                "importance": round(float(imp), 6),
                "importance_pct": round(float(imp * 100.0), 2),
            }
        )

    encoded_rows.sort(key=lambda r: r["importance"], reverse=True)
    grouped_rows = sorted(
        [
            {
                "feature": feat,
                "feature_type": "numeric" if feat in numeric_features else "categorical",
                "importance": round(float(val), 6),
                "importance_pct": round(float(val * 100.0), 2),
            }
            for feat, val in grouped_map.items()
        ],
        key=lambda r: r["importance"],
        reverse=True,
    )
    return grouped_rows, encoded_rows[:20], method


def build_feature_importance_artifact(
    cfg: Dict[str, Any],
    prod_model: Any,
    fitted_pipelines: Dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    data_source: str,
) -> Dict[str, Any]:
    """Extract per-model importances, permutation importances, and Ridge coefficients."""
    numeric_features = list(cfg["features"]["numeric"])
    categorical_features = list(cfg["features"]["categorical"])
    selected_features = get_selected_features(cfg)

    # 1. Production model tree importance
    grouped_rows, encoded_rows, _ = _extract_pipeline_importance(
        prod_model, numeric_features, categorical_features, selected_features
    )

    # 2. Per-model grouped importance + permutation importance for every candidate model
    by_model: Dict[str, Any] = {}
    for model_key, pipe in fitted_pipelines.items():
        m_grouped, m_encoded, m_method = _extract_pipeline_importance(
            pipe, numeric_features, categorical_features, selected_features
        )
        m_perm = permutation_importance(
            pipe,
            X_val,
            y_val,
            n_repeats=8,
            random_state=int(cfg["data"].get("random_state", 42)),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        m_perm_rows = sorted(
            [
                {
                    "feature": feat,
                    "feature_type": "numeric" if feat in numeric_features else "categorical",
                    "rmse_increase_mean_usd": round(float(mean_val), 2),
                    "rmse_increase_std_usd": round(float(std_val), 2),
                }
                for feat, mean_val, std_val in zip(
                    selected_features,
                    m_perm.importances_mean,
                    m_perm.importances_std,
                )
            ],
            key=lambda r: r["rmse_increase_mean_usd"],
            reverse=True,
        )
        by_model[model_key] = {
            "model_key": model_key,
            "model_label": MODEL_DISPLAY_NAMES.get(model_key, model_key),
            "method": m_method,
            "grouped_importance": m_grouped,
            "top_encoded_importance": m_encoded,
            "permutation_importance_val": m_perm_rows,
        }

    # 3. Ridge standardized coefficients (directionality in log-price space)
    ridge_coeffs: List[Dict[str, Any]] = []
    if "ridge" in fitted_pipelines:
        ridge_pipe = fitted_pipelines["ridge"]
        ridge_prep = ridge_pipe.named_steps["preprocessor"]
        ridge_reg = getattr(
            ridge_pipe.named_steps["regressor"],
            "regressor_",
            ridge_pipe.named_steps["regressor"],
        )
        if hasattr(ridge_reg, "coef_"):
            r_names = list(ridge_prep.get_feature_names_out())
            r_coefs = np.asarray(ridge_reg.coef_, dtype=float).ravel()
            ridge_coeffs = sorted(
                [
                    {
                        "encoded_feature": str(name),
                        "original_feature": _map_encoded_to_original(
                            str(name), numeric_features, categorical_features
                        ),
                        "coef_log_price": round(float(coef), 5),
                        "approx_pct_impact": round(float((np.expm1(coef)) * 100.0), 2),
                    }
                    for name, coef in zip(r_names, r_coefs)
                ],
                key=lambda r: abs(r["coef_log_price"]),
                reverse=True,
            )[:15]

    prod_perm = by_model.get("gradient_boosting", {}).get("permutation_importance_val", [])

    return {
        "data_source": data_source,
        "source_model": "models/model.joblib",
        "grouped_tree_importance": grouped_rows,
        "top_encoded_tree_importance": encoded_rows,
        "permutation_importance_val": prod_perm,
        "ridge_top_coefficients": ridge_coeffs,
        "by_model": by_model,
    }


def build_eda_artifacts(
    cfg: Dict[str, Any],
    raw_df: pd.DataFrame,
    data_source: str,
    max_sample_rows: int = 500,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Build exact EDA summary JSON and a lightweight stratified EDA sample CSV."""
    numeric_features = list(cfg["features"]["numeric"])
    categorical_features = list(cfg["features"]["categorical"])
    selected_features = get_selected_features(cfg)
    target_col = cfg["data"]["target_column"]
    random_state = int(cfg["data"].get("random_state", 42))

    # Missing value audit on raw dataset before filtering
    raw_missing_top = (
        raw_df.isna()
        .sum()
        .to_frame(name="missing_count")
        .assign(missing_pct=lambda d: (d["missing_count"] / max(len(raw_df), 1) * 100.0).round(2))
        .query("missing_count > 0")
        .sort_values("missing_pct", ascending=False)
        .head(12)
    )
    selected_missing = {
        col: int(raw_df[col].isna().sum()) for col in selected_features
    }

    clean_df = raw_df.dropna(subset=[target_col]).copy()
    clean_df = clean_df[clean_df[target_col] > 0].reset_index(drop=True)
    eda_df = clean_df[selected_features + [target_col]].copy()

    for col in INT_FEATURES:
        eda_df[col] = pd.to_numeric(eda_df[col], errors="coerce").fillna(
            pd.to_numeric(eda_df[col], errors="coerce").median()
        ).round().astype(int)
    for col in FLOAT_FEATURES:
        eda_df[col] = pd.to_numeric(eda_df[col], errors="coerce").fillna(
            pd.to_numeric(eda_df[col], errors="coerce").median()
        ).round(1)
    for col in categorical_features:
        mode_val = eda_df[col].dropna().astype(str).mode().iloc[0]
        eda_df[col] = eda_df[col].fillna(mode_val).astype(str).str.strip()
    eda_df[target_col] = pd.to_numeric(eda_df[target_col], errors="coerce").round(2)

    # Target distribution stats (raw vs log1p)
    price = eda_df[target_col]
    log_price = np.log1p(price)
    target_stats = {
        "count": int(len(price)),
        "mean": round(float(price.mean()), 2),
        "std": round(float(price.std()), 2),
        "min": round(float(price.min()), 2),
        "p25": round(float(price.quantile(0.25)), 2),
        "median": round(float(price.median()), 2),
        "p75": round(float(price.quantile(0.75)), 2),
        "p90": round(float(price.quantile(0.90)), 2),
        "max": round(float(price.max()), 2),
        "skew_raw": round(float(price.skew()), 4),
        "skew_log1p": round(float(log_price.skew()), 4),
    }

    # Numeric correlation matrix (selected numeric + SalePrice)
    corr_cols = numeric_features + [target_col]
    corr_df = eda_df[corr_cols].corr().round(4)
    corr_with_target = (
        corr_df[target_col]
        .drop(target_col)
        .sort_values(ascending=False)
        .to_dict()
    )

    # Categorical breakdown against SalePrice
    categorical_price_summary: Dict[str, List[Dict[str, Any]]] = {}
    for col in categorical_features:
        grouped = (
            eda_df.groupby(col)[target_col]
            .agg(["count", "median", "mean", "min", "max"])
            .sort_values("median", ascending=False)
            .reset_index()
        )
        categorical_price_summary[col] = [
            {
                "category": str(row[col]),
                "count": int(row["count"]),
                "median_price": round(float(row["median"]), 2),
                "mean_price": round(float(row["mean"]), 2),
                "min_price": round(float(row["min"]), 2),
                "max_price": round(float(row["max"]), 2),
            }
            for _, row in grouped.iterrows()
        ]

    # OverallQual breakdown
    qual_grouped = (
        eda_df.groupby("OverallQual")[target_col]
        .agg(["count", "median", "mean"])
        .sort_index()
        .reset_index()
    )
    overall_qual_summary = [
        {
            "overall_qual": int(row["OverallQual"]),
            "count": int(row["count"]),
            "median_price": round(float(row["median"]), 2),
            "mean_price": round(float(row["mean"]), 2),
        }
        for _, row in qual_grouped.iterrows()
    ]

    # Numeric descriptive stats
    numeric_summary: Dict[str, Dict[str, float]] = {}
    for col in numeric_features:
        s = eda_df[col]
        numeric_summary[col] = {
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "p25": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "p75": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
        }

    # Stratified sample across SalePrice deciles for lightweight interactive EDA CSV
    if len(eda_df) > max_sample_rows:
        strata = pd.qcut(eda_df[target_col], q=10, labels=False, duplicates="drop")
        per_bin = max(1, max_sample_rows // int(strata.nunique()))
        sampled_parts = []
        for _, grp in eda_df.groupby(strata):
            take = min(len(grp), per_bin)
            sampled_parts.append(grp.sample(n=take, random_state=random_state))
        sample_df = pd.concat(sampled_parts, ignore_index=True)
        if len(sample_df) < max_sample_rows:
            remaining = eda_df.drop(
                index=sample_df.index, errors="ignore"
            )
            extra = min(max_sample_rows - len(sample_df), len(remaining))
            if extra > 0:
                sample_df = pd.concat(
                    [sample_df, remaining.sample(n=extra, random_state=random_state)],
                    ignore_index=True,
                )
        sample_df = sample_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    else:
        sample_df = eda_df.copy()

    eda_summary = {
        "data_source": data_source,
        "raw_shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
        "clean_rows": int(len(eda_df)),
        "eda_sample_rows": int(len(sample_df)),
        "selected_features": selected_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target_column": target_col,
        "target_stats": target_stats,
        "numeric_summary": numeric_summary,
        "correlation_with_target": {k: round(float(v), 4) for k, v in corr_with_target.items()},
        "correlation_matrix": {
            "columns": corr_cols,
            "values": corr_df.values.tolist(),
        },
        "categorical_price_summary": categorical_price_summary,
        "overall_qual_summary": overall_qual_summary,
        "missing_values_audit": {
            "total_raw_columns_with_missing": int((raw_df.isna().sum() > 0).sum()),
            "top_raw_missing": [
                {
                    "column": str(col),
                    "missing_count": int(row["missing_count"]),
                    "missing_pct": float(row["missing_pct"]),
                }
                for col, row in raw_missing_top.iterrows()
            ],
            "selected_features_missing": selected_missing,
        },
    }

    return eda_summary, sample_df


def build_sample_inference_df(
    cfg: Dict[str, Any],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_rows: int = 10,
) -> pd.DataFrame:
    """Create a diverse 10-row sample CSV without SalePrice, validated by PredictionRequest."""
    selected_features = get_selected_features(cfg)

    val_combined = X_val.copy().reset_index(drop=True)
    val_combined["_sort_price"] = y_val.to_numpy(dtype=float)
    val_combined = val_combined.dropna(subset=selected_features).sort_values("_sort_price").reset_index(drop=True)

    # Pick evenly spaced quantile indices across budget -> mid -> luxury homes
    indices = np.linspace(0, len(val_combined) - 1, num=min(n_rows, len(val_combined)), dtype=int)
    chosen = val_combined.iloc[indices]

    validated_rows: List[Dict[str, Any]] = []
    for _, raw_row in chosen.iterrows():
        formatted = _format_feature_row(raw_row.to_dict(), selected_features)
        # Enforce strict compatibility with FastAPI's PredictionRequest schema
        req = PredictionRequest(**formatted)
        validated_rows.append(req.model_dump())

    return pd.DataFrame(validated_rows, columns=selected_features)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_prepare_artifacts(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_path: Optional[str] = None,
    fallback_synthetic: bool = False,
    eda_rows: int = 500,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Generate all lightweight artifacts inside streamlit_app/artifacts/."""
    cfg = load_config()
    artifacts_cfg = cfg.get("artifacts", {})

    # Read-only load of existing production MLOps artifacts
    prod_model = load_model(artifacts_cfg.get("model_path", "models/model.joblib"))
    model_meta = _load_json(resolve_path(artifacts_cfg.get("metadata_path", "models/model_meta.json")))
    ref_stats = _load_json(resolve_path(artifacts_cfg.get("reference_stats_path", "models/reference_stats.json")))

    raw_df, data_source = load_source_dataframe(
        cfg=cfg,
        data_path=data_path,
        fallback_synthetic=fallback_synthetic,
        prod_model=prod_model,
        ref_stats=ref_stats,
        model_meta=model_meta,
    )

    X_train, X_val, y_train, y_val, _ = prepare_train_val_data(raw_df, cfg)
    X_all = pd.concat([X_train, X_val], ignore_index=True)
    y_all = pd.concat([y_train, y_val], ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Evaluating 3 regression models (source: {data_source})...")
    comparison_artifact, fitted_pipelines = build_model_comparison_artifact(
        cfg=cfg,
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val,
        model_meta=model_meta,
        data_source=data_source,
    )
    _write_json(comparison_artifact, output_dir / "model_comparison.json")

    print(f"[2/5] Computing {cv_folds}-fold learning curves (Ridge, Random Forest, Gradient Boosting)...")
    learning_curves_artifact = build_learning_curves_artifact(
        cfg=cfg,
        X_all=X_all,
        y_all=y_all,
        data_source=data_source,
        cv_folds=cv_folds,
        n_jobs=1,
    )
    _write_json(learning_curves_artifact, output_dir / "learning_curves.json")

    print("[3/5] Extracting tree, permutation, and Ridge feature importances...")
    feature_importance_artifact = build_feature_importance_artifact(
        cfg=cfg,
        prod_model=prod_model,
        fitted_pipelines=fitted_pipelines,
        X_val=X_val,
        y_val=y_val,
        data_source=data_source,
    )
    _write_json(feature_importance_artifact, output_dir / "feature_importance.json")

    print(f"[4/5] Building EDA summary & lightweight sample CSV ({eda_rows} max rows)...")
    eda_summary, eda_sample_df = build_eda_artifacts(
        cfg=cfg,
        raw_df=raw_df,
        data_source=data_source,
        max_sample_rows=eda_rows,
    )
    _write_json(eda_summary, output_dir / "eda_summary.json")
    eda_sample_df.to_csv(output_dir / "eda_sample.csv", index=False)

    print("[5/6] Creating schema-validated sample_inference.csv (10 rows, without SalePrice)...")
    sample_inf_df = build_sample_inference_df(cfg=cfg, X_val=X_val, y_val=y_val, n_rows=10)
    sample_inf_df.to_csv(output_dir / "sample_inference.csv", index=False)

    print("[6/6] Saving compressed candidate models (ridge & random_forest) inside streamlit_app/artifacts/models/...")
    candidate_models_dir = output_dir / "models"
    candidate_models_dir.mkdir(parents=True, exist_ok=True)
    prod_best_name = str(model_meta.get("best_model_name", "gradient_boosting"))
    saved_candidate_models: Dict[str, str] = {}
    for model_key, pipe in fitted_pipelines.items():
        if model_key == prod_best_name:
            # Production model is loaded read-only directly from models/model.joblib
            continue
        target_model_file = candidate_models_dir / f"{model_key}.joblib"
        joblib.dump(pipe, target_model_file, compress=3)
        saved_candidate_models[model_key] = f"models/{model_key}.joblib"

    generated_files = [
        "model_comparison.json",
        "learning_curves.json",
        "feature_importance.json",
        "eda_summary.json",
        "eda_sample.csv",
        "sample_inference.csv",
    ] + list(saved_candidate_models.values())
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "total_rows_used": int(len(X_all)),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "eda_sample_rows": int(len(eda_sample_df)),
        "sample_inference_rows": int(len(sample_inf_df)),
        "production_model_name": model_meta.get("best_model_name", "gradient_boosting"),
        "production_model_metrics": model_meta.get("metrics", {}),
        "files": {
            fname: {
                "size_bytes": int((output_dir / fname).stat().st_size),
            }
            for fname in generated_files
        },
    }
    _write_json(manifest, output_dir / "artifacts_manifest.json")

    print("\nArtifacts successfully generated in:", output_dir)
    for fname in generated_files + ["artifacts_manifest.json"]:
        size_kb = (output_dir / fname).stat().st_size / 1024.0
        print(f"  - {fname:<26} ({size_kb:6.1f} KB)")

    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare lightweight Streamlit portfolio artifacts without modifying MLOps files."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional explicit path to Kaggle Ames Housing train.csv (default: data/train.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Target artifact directory (default: streamlit_app/artifacts).",
    )
    parser.add_argument(
        "--eda-rows",
        type=int,
        default=500,
        help="Maximum stratified rows to store in eda_sample.csv (default: 500).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds for learning curves (default: 5).",
    )
    parser.add_argument(
        "--fallback-synthetic",
        action="store_true",
        help="If train.csv is unavailable, generate reference-calibrated fallback data from models/ artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run_prepare_artifacts(
            output_dir=Path(args.output_dir),
            data_path=args.data_path,
            fallback_synthetic=args.fallback_synthetic,
            eda_rows=args.eda_rows,
            cv_folds=args.cv_folds,
        )
    except FileNotFoundError as exc:
        print(f"\n[DATASET NOT FOUND]\n{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
