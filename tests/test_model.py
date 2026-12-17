"""Unit tests for regression model pipeline, metrics, serialization, and MLflow trainer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.data_preprocessor import build_preprocessor
from src.models.model import (
    build_model_pipeline,
    evaluate_regression,
    load_model,
    save_model,
)
from src.models.trainer import train_and_evaluate
from src.utils.config import get_selected_features, load_config
from tests.test_preprocessing import make_sample_dataframe


@pytest.mark.parametrize("model_name", ["ridge", "random_forest", "gradient_boosting"])
def test_model_pipeline_fit_and_predict_positive_prices(model_name: str) -> None:
    cfg = load_config()
    df = make_sample_dataframe(n_rows=60)
    selected_features = get_selected_features(cfg)

    X = df[selected_features]
    y = df["SalePrice"]

    preprocessor = build_preprocessor(
        cfg["features"]["numeric"], cfg["features"]["categorical"]
    )
    params = {"n_estimators": 10, "random_state": 42} if model_name != "ridge" else {"alpha": 1.0}
    pipeline = build_model_pipeline(
        preprocessor=preprocessor,
        model_name=model_name,
        model_params=params,
        use_log_target=True,
    )

    pipeline.fit(X.iloc[:45], y.iloc[:45])
    preds = pipeline.predict(X.iloc[45:])

    assert preds.shape == (15,)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()


def test_unsupported_model_raises_value_error() -> None:
    cfg = load_config()
    preprocessor = build_preprocessor(
        cfg["features"]["numeric"], cfg["features"]["categorical"]
    )
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model_pipeline(preprocessor=preprocessor, model_name="invalid_model")


def test_evaluate_regression_metrics() -> None:
    y_true = np.array([100000.0, 200000.0, 300000.0])
    y_pred = np.array([110000.0, 190000.0, 300000.0])

    metrics = evaluate_regression(y_true, y_pred)
    assert set(metrics.keys()) == {"rmse", "mae", "r2", "rmsle"}
    assert metrics["rmse"] > 0
    assert metrics["mae"] > 0
    assert metrics["r2"] > 0.95
    assert metrics["rmsle"] > 0


def test_save_and_load_model_predictions_match(tmp_path: Path) -> None:
    cfg = load_config()
    df = make_sample_dataframe(n_rows=40)
    selected_features = get_selected_features(cfg)

    preprocessor = build_preprocessor(
        cfg["features"]["numeric"], cfg["features"]["categorical"]
    )
    pipeline = build_model_pipeline(
        preprocessor=preprocessor,
        model_name="ridge",
        model_params={"alpha": 5.0},
    )
    pipeline.fit(df[selected_features], df["SalePrice"])

    model_file = tmp_path / "model.joblib"
    save_model(pipeline, model_file)
    reloaded = load_model(model_file)

    orig_preds = pipeline.predict(df[selected_features].iloc[:5])
    reloaded_preds = reloaded.predict(df[selected_features].iloc[:5])
    np.testing.assert_allclose(orig_preds, reloaded_preds, rtol=1e-6)


def test_train_and_evaluate_end_to_end_mlflow_and_artifacts(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config())
    df = make_sample_dataframe(n_rows=80)

    # Direct outputs to temporary directory so tests stay isolated
    cfg["mlflow"]["tracking_uri"] = (tmp_path / "mlruns").as_uri()
    cfg["mlflow"]["experiment_name"] = "test-house-price-exp"
    cfg["artifacts"]["model_path"] = str(tmp_path / "models" / "model.joblib")
    cfg["artifacts"]["metadata_path"] = str(tmp_path / "models" / "model_meta.json")
    cfg["artifacts"]["reference_stats_path"] = str(tmp_path / "models" / "reference_stats.json")
    cfg["logging"]["log_file"] = str(tmp_path / "logs" / "app.log")
    cfg["training"]["models"] = {
        "ridge": {"alpha": 10.0},
        "random_forest": {"n_estimators": 15, "max_depth": 6, "random_state": 42},
    }

    summary = train_and_evaluate(config=cfg, df=df)

    assert summary["best_model_name"] in {"ridge", "random_forest"}
    assert (tmp_path / "models" / "model.joblib").is_file()
    assert (tmp_path / "models" / "model_meta.json").is_file()
    assert (tmp_path / "models" / "reference_stats.json").is_file()

    meta = json.loads((tmp_path / "models" / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["best_model_name"] == summary["best_model_name"]
    assert "rmse" in meta["metrics"]
    assert "mae" in meta["metrics"]
    assert "r2" in meta["metrics"]
