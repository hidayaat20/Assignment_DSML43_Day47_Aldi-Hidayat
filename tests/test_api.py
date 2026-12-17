"""Unit tests for FastAPI serving endpoints (/health, /predict, /metrics) and Pydantic schemas."""

from __future__ import annotations

from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import PredictionRequest
from src.utils.config import get_selected_features, load_config


def _valid_sample_payload() -> Dict[str, Any]:
    """Return a realistic valid Ames Housing feature payload matching config/config.yaml."""
    return {
        "OverallQual": 7,
        "GrLivArea": 1710.0,
        "GarageCars": 2,
        "TotalBsmtSF": 856.0,
        "FullBath": 2,
        "YearBuilt": 2003,
        "LotArea": 8450.0,
        "Neighborhood": "CollgCr",
        "KitchenQual": "Gd",
        "ExterQual": "Gd",
    }


def _invalid_sample_payload() -> Dict[str, Any]:
    """Return an invalid payload violating range, type, and categorical constraints."""
    return {
        "OverallQual": 15,  # Out of valid range 1..10
        "GrLivArea": -500.0,  # Must be > 0
        "GarageCars": 2,
        "TotalBsmtSF": 856.0,
        "FullBath": 2,
        "YearBuilt": 1700,  # Out of valid range 1800..2030
        "LotArea": 8450.0,
        "Neighborhood": "CollgCr",
        "KitchenQual": "INVALID",  # Not in allowed quality grades
        "ExterQual": "Gd",
    }


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide a FastAPI TestClient with lifespan startup/shutdown executed."""
    with TestClient(app) as test_client:
        yield test_client


def test_prediction_request_schema_matches_config_features() -> None:
    cfg = load_config()
    expected_features = set(get_selected_features(cfg))
    schema_fields = set(PredictionRequest.model_fields.keys())
    assert schema_fields == expected_features


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers

    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert isinstance(data["model_name"], str) and len(data["model_name"]) > 0
    assert isinstance(data["model_version"], str) and len(data["model_version"]) > 0
    assert isinstance(data["project_version"], str) and len(data["project_version"]) > 0


def test_predict_endpoint_valid_sample(client: TestClient) -> None:
    payload = _valid_sample_payload()
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers

    data = response.json()
    assert set(data.keys()) == {"predicted_price", "model_version", "latency_ms"}
    assert isinstance(data["predicted_price"], float)
    assert data["predicted_price"] > 0.0
    assert isinstance(data["model_version"], str) and len(data["model_version"]) > 0
    assert isinstance(data["latency_ms"], float)
    assert data["latency_ms"] >= 0.0


def test_predict_endpoint_invalid_sample_returns_422(client: TestClient) -> None:
    payload = _invalid_sample_payload()
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "X-Request-ID" in response.headers

    data = response.json()
    assert data["error"] == "ValidationError"
    assert data["status_code"] == 422
    assert isinstance(data["request_id"], str) and len(data["request_id"]) > 0
    assert isinstance(data["detail"], list) and len(data["detail"]) >= 1


def test_predict_endpoint_internal_error_returns_500(client: TestClient) -> None:
    class _BrokenModel:
        def predict(self, _X: Any) -> Any:
            raise RuntimeError("Simulated inference failure")

    original_model = app.state.model
    app.state.model = _BrokenModel()
    try:
        response = client.post("/predict", json=_valid_sample_payload())
    finally:
        app.state.model = original_model

    assert response.status_code == 500
    assert "X-Request-ID" in response.headers

    data = response.json()
    assert data["error"] == "InternalServerError"
    assert data["status_code"] == 500
    assert isinstance(data["request_id"], str) and len(data["request_id"]) > 0
    assert "internal error" in data["detail"].lower()


def test_metrics_endpoint_exposes_prometheus_metrics(client: TestClient) -> None:
    # Trigger one valid and one invalid request so metrics are populated
    valid_resp = client.post("/predict", json=_valid_sample_payload())
    assert valid_resp.status_code == 200

    invalid_resp = client.post("/predict", json=_invalid_sample_payload())
    assert invalid_resp.status_code == 422

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers.get("content-type", "")

    body = metrics_resp.text
    # Standard metrics from prometheus-fastapi-instrumentator
    assert "http_requests_total" in body
    assert "http_request_duration_seconds" in body

    # Custom Prometheus metrics required for Grafana monitoring
    assert "house_price_prediction_dollars_bucket" in body
    assert "house_price_prediction_dollars_count" in body
    assert "house_price_prediction_errors_total" in body
    assert 'error_type="validation_error"' in body
    assert "house_price_feature_value" in body
    assert 'feature_name="GrLivArea"' in body
    assert 'feature_name="OverallQual"' in body
    assert "house_price_api_memory_rss_mb" in body
    assert "house_price_api_cpu_percent" in body
