"""Model training orchestrator with structured JSON logging and MLflow tracking."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models.signature import infer_signature

from src.data.data_loader import load_house_price_data
from src.data.data_preprocessor import build_preprocessor, prepare_train_val_data
from src.models.model import build_model_pipeline, evaluate_regression, save_model
from src.utils.config import get_selected_features, load_config, resolve_path
from src.utils.logger import (
    get_logger,
    log_preprocessing_event,
    log_training_event,
)


def _resolve_mlflow_tracking_uri(raw_uri: str) -> str:
    """Normalize local file tracking URIs safely across Windows/Linux while keeping HTTP URIs intact."""
    if raw_uri.startswith(("http://", "https://", "sqlite://", "postgresql://", "mysql://")):
        return raw_uri
    if raw_uri.startswith("file:"):
        rel_part = raw_uri.removeprefix("file:").lstrip("/")
        if rel_part.startswith("./"):
            rel_part = rel_part[2:]
        return resolve_path(rel_part or "mlruns").as_uri()
    return resolve_path(raw_uri).as_uri()


def _save_json(data: Dict[str, Any], relative_path: str | Path) -> Path:
    """Write dictionary to a relative JSON path."""
    target = resolve_path(relative_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)
    return target


def train_and_evaluate(
    config: Optional[Dict[str, Any]] = None,
    df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Execute end-to-end training pipeline with MLflow tracking and artifact persistence."""
    cfg = config or load_config()
    logger = get_logger(
        __name__,
        log_file=cfg.get("logging", {}).get("log_file", "logs/app.log"),
        level=cfg.get("logging", {}).get("level", "INFO"),
    )

    # 1. Load & preprocess dataset
    raw_df = df if df is not None else load_house_price_data(cfg)
    X_train, X_val, y_train, y_val, ref_stats = prepare_train_val_data(raw_df, cfg)

    numeric_features = list(cfg["features"]["numeric"])
    categorical_features = list(cfg["features"]["categorical"])
    selected_features = get_selected_features(cfg)

    log_preprocessing_event(
        logger,
        stage="preprocessor_ready",
        message="Configured ColumnTransformer for numeric and categorical features.",
        metadata={
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
    )

    # 2. Configure MLflow tracking
    mlflow_cfg = cfg.get("mlflow", {})
    tracking_uri = _resolve_mlflow_tracking_uri(
        mlflow_cfg.get("tracking_uri", "file:./mlruns")
    )
    experiment_name = mlflow_cfg.get("experiment_name", "house-price-prediction")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    training_cfg = cfg["training"]
    use_log_target = bool(training_cfg.get("use_log_target", True))
    models_cfg: Dict[str, Dict[str, Any]] = training_cfg.get("models", {})
    primary_metric = training_cfg.get("primary_metric", "rmse")

    best_model_name: Optional[str] = None
    best_pipeline = None
    best_metrics: Dict[str, float] = {}
    best_run_id: Optional[str] = None
    best_score = float("inf")
    all_results: Dict[str, Dict[str, Any]] = {}

    # 3. Train and log each configured candidate model
    for model_name, model_params in models_cfg.items():
        start_time = time.perf_counter()
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipeline = build_model_pipeline(
            preprocessor=preprocessor,
            model_name=model_name,
            model_params=model_params,
            use_log_target=use_log_target,
        )

        log_training_event(
            logger,
            model_name=model_name,
            message=f"Starting training run for {model_name}.",
            metadata={"hyperparameters": model_params, "use_log_target": use_log_target},
        )

        with mlflow.start_run(run_name=f"{model_name}_run") as run:
            pipeline.fit(X_train, y_train)
            y_val_pred = pipeline.predict(X_val)
            metrics = evaluate_regression(y_val.to_numpy(), y_val_pred)
            duration_sec = round(time.perf_counter() - start_time, 3)

            # Log hyperparameters, tags, metrics, and model artifact to MLflow
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "use_log_target": use_log_target,
                    "num_features": len(selected_features),
                    **{f"param_{k}": v for k, v in (model_params or {}).items()},
                }
            )
            mlflow.set_tags(
                {
                    "selected_features": ",".join(selected_features),
                    "project_version": cfg.get("project", {}).get("version", "1.0.0"),
                }
            )
            mlflow.log_metrics({**metrics, "training_duration_sec": duration_sec})

            signature = infer_signature(X_train, y_val_pred)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                pip_requirements=[
                    "scikit-learn==1.5.1",
                    "numpy==1.26.4",
                    "pandas==2.2.2",
                ],
            )

            run_id = run.info.run_id
            all_results[model_name] = {
                "run_id": run_id,
                "metrics": metrics,
                "params": model_params,
                "duration_sec": duration_sec,
            }

            log_training_event(
                logger,
                model_name=model_name,
                message=f"Completed training run for {model_name}.",
                metadata={
                    "mlflow_run_id": run_id,
                    "metrics": metrics,
                    "duration_sec": duration_sec,
                },
            )

            metric_value = metrics[primary_metric]
            if metric_value < best_score:
                best_score = metric_value
                best_model_name = model_name
                best_pipeline = pipeline
                best_metrics = metrics
                best_run_id = run_id

    if best_pipeline is None or best_model_name is None:
        raise RuntimeError("No models were trained. Check 'training.models' in config.yaml.")

    # 4. Persist best model pipeline, metadata, and reference stats
    artifacts_cfg = cfg.get("artifacts", {})
    rel_model_path = artifacts_cfg.get("model_path", "models/model.joblib")
    rel_meta_path = artifacts_cfg.get("metadata_path", "models/model_meta.json")
    rel_stats_path = artifacts_cfg.get("reference_stats_path", "models/reference_stats.json")

    save_model(best_pipeline, rel_model_path)
    _save_json(ref_stats, rel_stats_path)

    metadata_payload = {
        "best_model_name": best_model_name,
        "mlflow_run_id": best_run_id,
        "experiment_name": experiment_name,
        "metrics": best_metrics,
        "selected_features": selected_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "model_path": str(rel_model_path),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _save_json(metadata_payload, rel_meta_path)

    log_training_event(
        logger,
        model_name=best_model_name,
        message="Selected and persisted best regression pipeline.",
        metadata={
            "primary_metric": primary_metric,
            "best_metrics": best_metrics,
            "mlflow_run_id": best_run_id,
            "saved_model_path": str(rel_model_path),
            "saved_reference_stats_path": str(rel_stats_path),
        },
    )

    return {
        "best_model_name": best_model_name,
        "best_run_id": best_run_id,
        "best_metrics": best_metrics,
        "model_path": str(rel_model_path),
        "all_results": all_results,
    }


def main() -> None:
    """CLI entrypoint for training."""
    summary = train_and_evaluate()
    print(
        f"Training complete! Best model: {summary['best_model_name']} | "
        f"RMSE: {summary['best_metrics']['rmse']:.2f} | "
        f"MAE: {summary['best_metrics']['mae']:.2f} | "
        f"R2: {summary['best_metrics']['r2']:.4f} | "
        f"Saved to: {summary['model_path']}"
    )


if __name__ == "__main__":
    main()
