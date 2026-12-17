"""FastAPI serving layer for House Price Prediction with structured logging and Prometheus metrics."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

import numpy as np
import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.models.model import load_model
from src.utils.config import get_selected_features, load_config, resolve_path
from src.utils.logger import (
    get_logger,
    log_prediction_event,
    log_system_performance_event,
)

# ---------------------------------------------------------------------------
# Custom Prometheus Metrics (exposed via /metrics alongside instrumentator)
# ---------------------------------------------------------------------------
PREDICTION_PRICE_HISTOGRAM = Histogram(
    name="house_price_prediction_dollars",
    documentation="Distribution of predicted house sale prices in USD.",
    buckets=(
        50_000,
        100_000,
        150_000,
        200_000,
        250_000,
        300_000,
        400_000,
        500_000,
        750_000,
        1_000_000,
    ),
)

PREDICTION_ERRORS_COUNTER = Counter(
    name="house_price_prediction_errors_total",
    documentation="Total number of prediction API errors by error type and HTTP status code.",
    labelnames=("error_type", "status_code"),
)
# Pre-initialize common error labels so series exist immediately for Grafana panels
PREDICTION_ERRORS_COUNTER.labels(error_type="validation_error", status_code="422").inc(0)
PREDICTION_ERRORS_COUNTER.labels(error_type="internal_error", status_code="500").inc(0)

FEATURE_VALUE_GAUGE = Gauge(
    name="house_price_feature_value",
    documentation="Latest observed value of key numeric house features.",
    labelnames=("feature_name",),
)

PREDICTION_LATENCY_HISTOGRAM = Histogram(
    name="house_price_prediction_latency_ms",
    documentation="End-to-end model prediction latency in milliseconds.",
    buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000),
)

API_MEMORY_RSS_MB_GAUGE = Gauge(
    name="house_price_api_memory_rss_mb",
    documentation="Current API process resident memory (RSS) usage in megabytes.",
)

API_CPU_PERCENT_GAUGE = Gauge(
    name="house_price_api_cpu_percent",
    documentation="Current system CPU utilization percentage.",
)

FEATURE_DRIFT_COUNTER = Counter(
    name="house_price_feature_drift_total",
    documentation="Count of incoming requests with out-of-distribution feature values.",
    labelnames=("feature_name",),
)

_PROCESS = psutil.Process(os.getpid())
# Prime non-blocking CPU percent measurement once at import time
psutil.cpu_percent(interval=None)
_PROCESS.cpu_percent(interval=None)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _load_json_if_exists(relative_path: str) -> Dict[str, Any]:
    """Load a JSON artifact from a relative project path if it exists."""
    target = resolve_path(relative_path)
    if not target.is_file():
        return {}
    with target.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _build_model_version(config: Dict[str, Any], metadata: Dict[str, Any]) -> str:
    """Construct a deterministic human-readable model version string."""
    project_version = str(config.get("project", {}).get("version", "1.0.0"))
    best_model = str(metadata.get("best_model_name", "unknown"))
    run_id = str(metadata.get("mlflow_run_id", "")).strip()
    if run_id:
        return f"{best_model}-v{project_version}-{run_id[:8]}"
    if best_model != "unknown":
        return f"{best_model}-v{project_version}"
    return f"v{project_version}"


def _collect_system_metrics() -> Dict[str, float]:
    """Collect non-blocking process memory and CPU metrics and update Prometheus gauges."""
    memory_rss_mb = round(_PROCESS.memory_info().rss / (1024 * 1024), 2)
    memory_percent = round(float(_PROCESS.memory_percent()), 2)
    cpu_percent = round(float(psutil.cpu_percent(interval=None)), 2)
    process_cpu_percent = round(float(_PROCESS.cpu_percent(interval=None)), 2)

    API_MEMORY_RSS_MB_GAUGE.set(memory_rss_mb)
    API_CPU_PERCENT_GAUGE.set(cpu_percent)

    return {
        "memory_rss_mb": memory_rss_mb,
        "memory_percent": memory_percent,
        "cpu_percent": cpu_percent,
        "process_cpu_percent": process_cpu_percent,
    }


def _detect_input_drift(
    payload_dict: Dict[str, Any],
    reference_stats: Dict[str, Any],
    z_threshold: float,
) -> List[str]:
    """Check incoming request against training reference stats for drift monitoring."""
    if not reference_stats:
        return []

    drift_flags: List[str] = []
    numeric_stats = reference_stats.get("numeric", {})
    for feature_name, stats in numeric_stats.items():
        if feature_name not in payload_dict:
            continue
        std_val = float(stats.get("std", 0.0))
        mean_val = float(stats.get("mean", 0.0))
        if std_val > 1e-9:
            z_score = abs(float(payload_dict[feature_name]) - mean_val) / std_val
            if z_score > z_threshold:
                drift_flags.append(f"{feature_name}:z={z_score:.2f}")
                FEATURE_DRIFT_COUNTER.labels(feature_name=feature_name).inc()

    categorical_stats = reference_stats.get("categorical", {})
    for feature_name, stats in categorical_stats.items():
        if feature_name not in payload_dict:
            continue
        known = stats.get("known_categories", [])
        val = str(payload_dict[feature_name])
        if known and val not in known:
            drift_flags.append(f"{feature_name}:unseen={val}")
            FEATURE_DRIFT_COUNTER.labels(feature_name=feature_name).inc()

    return drift_flags


def _get_request_id(request: Request) -> str:
    """Retrieve or generate a correlation request ID for the current HTTP request."""
    req_id = getattr(request.state, "request_id", None)
    if not req_id:
        req_id = uuid.uuid4().hex[:12]
        request.state.request_id = req_id
    return req_id


def _get_app_logger(fastapi_app: FastAPI) -> logging.Logger:
    """Return configured structured JSON logger from app state or initialize fallback."""
    logger = getattr(fastapi_app.state, "logger", None)
    if logger is not None:
        return logger
    cfg = getattr(fastapi_app.state, "config", None) or load_config()
    log_cfg = cfg.get("logging", {})
    logger = get_logger(
        "src.api.main",
        log_file=log_cfg.get("log_file", "logs/app.log"),
        level=log_cfg.get("level", "INFO"),
    )
    fastapi_app.state.logger = logger
    return logger


def initialize_app_state(fastapi_app: FastAPI, config: Optional[Dict[str, Any]] = None) -> None:
    """Load config, model pipeline, metadata, reference stats, and structured logger."""
    cfg = config or load_config()
    log_cfg = cfg.get("logging", {})
    logger = get_logger(
        "src.api.main",
        log_file=log_cfg.get("log_file", "logs/app.log"),
        level=log_cfg.get("level", "INFO"),
    )

    artifacts_cfg = cfg.get("artifacts", {})
    model_path = artifacts_cfg.get("model_path", "models/model.joblib")
    metadata_path = artifacts_cfg.get("metadata_path", "models/model_meta.json")
    ref_stats_path = artifacts_cfg.get("reference_stats_path", "models/reference_stats.json")

    model = load_model(model_path)
    metadata = _load_json_if_exists(metadata_path)
    reference_stats = _load_json_if_exists(ref_stats_path)
    model_version = _build_model_version(cfg, metadata)

    fastapi_app.state.config = cfg
    fastapi_app.state.logger = logger
    fastapi_app.state.model = model
    fastapi_app.state.model_metadata = metadata
    fastapi_app.state.reference_stats = reference_stats
    fastapi_app.state.model_version = model_version
    fastapi_app.state.selected_features = get_selected_features(cfg)
    fastapi_app.state.numeric_features = list(cfg.get("features", {}).get("numeric", []))
    fastapi_app.state.drift_threshold = float(
        cfg.get("monitoring", {}).get("drift_z_score_threshold", 3.0)
    )
    fastapi_app.state.initialized = True

    sys_metrics = _collect_system_metrics()
    log_system_performance_event(
        logger,
        endpoint="startup",
        message="Loaded model pipeline and initialized FastAPI serving state.",
        metadata={
            "model_path": model_path,
            "model_name": metadata.get("best_model_name", "unknown"),
            "model_version": model_version,
            "num_features": len(fastapi_app.state.selected_features),
            **sys_metrics,
        },
    )


def _ensure_initialized(fastapi_app: FastAPI) -> None:
    """Lazy-initialize artifacts if app was invoked without lifespan (e.g. non-CM TestClient)."""
    if not getattr(fastapi_app.state, "initialized", False):
        initialize_app_state(fastapi_app)


# ---------------------------------------------------------------------------
# FastAPI Application & Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Load serving artifacts on startup and log shutdown cleanly."""
    initialize_app_state(fastapi_app)
    yield
    logger = getattr(fastapi_app.state, "logger", None)
    if logger is not None:
        log_system_performance_event(
            logger,
            endpoint="shutdown",
            message="Shutting down House Price Prediction API.",
            metadata=_collect_system_metrics(),
        )


_INITIAL_CONFIG = load_config()
_PROJECT_CFG = _INITIAL_CONFIG.get("project", {})

app = FastAPI(
    title="House Price Prediction API",
    description=(
        "Production-grade FastAPI serving layer for House Price Prediction "
        "with strict Pydantic validation, structured JSON logging, and Prometheus metrics."
    ),
    version=str(_PROJECT_CFG.get("version", "1.0.0")),
    lifespan=lifespan,
)

# Attach Prometheus FastAPI Instrumentator on /metrics
Instrumentator(
    should_group_status_codes=False,
    should_ignore_untemplated=True,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


# ---------------------------------------------------------------------------
# Request Correlation Middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def attach_request_context(request: Request, call_next: Any) -> Any:
    """Attach correlation ID and start timestamp to every incoming HTTP request."""
    request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.start_time = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


# ---------------------------------------------------------------------------
# Structured Exception Handlers (422, HTTPException, 500)
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return structured 422 JSON response and record Prometheus/log telemetry."""
    request_id = _get_request_id(request)
    start_time = getattr(request.state, "start_time", time.perf_counter())
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    PREDICTION_ERRORS_COUNTER.labels(
        error_type="validation_error",
        status_code=str(status.HTTP_422_UNPROCESSABLE_ENTITY),
    ).inc()

    # Ensure validation errors are strictly JSON-serializable
    safe_errors = jsonable_encoder(
        exc.errors(),
        custom_encoder={Exception: str},
    )

    logger = _get_app_logger(request.app)
    sys_metrics = _collect_system_metrics()
    log_prediction_event(
        logger,
        request_id=request_id,
        message="Prediction request rejected due to input validation error.",
        metadata={
            "status": "validation_error",
            "http_status": status.HTTP_422_UNPROCESSABLE_ENTITY,
            "latency_ms": latency_ms,
            "error_count": len(safe_errors),
            "errors": safe_errors,
        },
        level=logging.WARNING,
    )
    log_system_performance_event(
        logger,
        endpoint=request.url.path,
        message="Completed request with validation error.",
        metadata={
            "request_id": request_id,
            "http_status": status.HTTP_422_UNPROCESSABLE_ENTITY,
            "latency_ms": latency_ms,
            **sys_metrics,
        },
        level=logging.WARNING,
    )

    body = ErrorResponse(
        error="ValidationError",
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        request_id=request_id,
        detail=safe_errors,
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=body.model_dump(),
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> JSONResponse:
    """Return structured JSON for raised HTTPExceptions."""
    request_id = _get_request_id(request)
    if exc.status_code >= 500:
        PREDICTION_ERRORS_COUNTER.labels(
            error_type="internal_error",
            status_code=str(exc.status_code),
        ).inc()

    body = ErrorResponse(
        error="HTTPException",
        status_code=exc.status_code,
        request_id=request_id,
        detail=exc.detail,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=body.model_dump(),
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Catch unexpected server exceptions and return structured HTTP 500 JSON."""
    request_id = _get_request_id(request)
    start_time = getattr(request.state, "start_time", time.perf_counter())
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    PREDICTION_ERRORS_COUNTER.labels(
        error_type="internal_error",
        status_code=str(status.HTTP_500_INTERNAL_SERVER_ERROR),
    ).inc()

    logger = _get_app_logger(request.app)
    sys_metrics = _collect_system_metrics()
    log_prediction_event(
        logger,
        request_id=request_id,
        message="Unhandled internal server error during request processing.",
        metadata={
            "status": "error",
            "http_status": status.HTTP_500_INTERNAL_SERVER_ERROR,
            "latency_ms": latency_ms,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        },
        level=logging.ERROR,
    )
    log_system_performance_event(
        logger,
        endpoint=request.url.path,
        message="Request failed with internal server error.",
        metadata={
            "request_id": request_id,
            "http_status": status.HTTP_500_INTERNAL_SERVER_ERROR,
            "latency_ms": latency_ms,
            **sys_metrics,
        },
        level=logging.ERROR,
    )

    body = ErrorResponse(
        error="InternalServerError",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        request_id=request_id,
        detail="An internal error occurred while processing the request.",
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=body.model_dump(),
        headers={"X-Request-ID": request_id},
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["Health"],
    summary="Check service health and loaded model status",
)
def health_check(request: Request) -> Any:
    """Return service health and model readiness metadata."""
    _ensure_initialized(request.app)
    request_id = _get_request_id(request)
    start_time = getattr(request.state, "start_time", time.perf_counter())

    model = getattr(request.app.state, "model", None)
    cfg = getattr(request.app.state, "config", _INITIAL_CONFIG)
    metadata = getattr(request.app.state, "model_metadata", {})
    model_version = getattr(request.app.state, "model_version", "unknown")
    project_version = str(cfg.get("project", {}).get("version", "1.0.0"))
    model_name = str(metadata.get("best_model_name", "unknown"))

    sys_metrics = _collect_system_metrics()
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
    logger = _get_app_logger(request.app)

    if model is None:
        log_system_performance_event(
            logger,
            endpoint="/health",
            message="Health check reported model not loaded.",
            metadata={
                "request_id": request_id,
                "http_status": status.HTTP_503_SERVICE_UNAVAILABLE,
                "latency_ms": latency_ms,
                **sys_metrics,
            },
            level=logging.WARNING,
        )
        body = ErrorResponse(
            error="ModelNotLoaded",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            request_id=request_id,
            detail="Model pipeline is not loaded in memory.",
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    log_system_performance_event(
        logger,
        endpoint="/health",
        message="Health check succeeded.",
        metadata={
            "request_id": request_id,
            "http_status": status.HTTP_200_OK,
            "latency_ms": latency_ms,
            **sys_metrics,
        },
    )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=model_name,
        model_version=model_version,
        project_version=project_version,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Input validation error"},
        500: {"model": ErrorResponse, "description": "Internal inference failure"},
    },
    tags=["Prediction"],
    summary="Predict house sale price from property features",
)
def predict(payload: PredictionRequest, request: Request) -> Any:
    """Run house price prediction using the loaded scikit-learn pipeline."""
    _ensure_initialized(request.app)
    request_id = _get_request_id(request)
    start_time = time.perf_counter()
    logger = _get_app_logger(request.app)

    model = getattr(request.app.state, "model", None)
    selected_features: List[str] = getattr(request.app.state, "selected_features", [])
    numeric_features: List[str] = getattr(request.app.state, "numeric_features", [])
    model_version: str = getattr(request.app.state, "model_version", "unknown")
    reference_stats: Dict[str, Any] = getattr(request.app.state, "reference_stats", {})
    drift_threshold: float = getattr(request.app.state, "drift_threshold", 3.0)

    payload_dict = payload.model_dump()
    input_summary = {
        "OverallQual": payload_dict["OverallQual"],
        "GrLivArea": payload_dict["GrLivArea"],
        "YearBuilt": payload_dict["YearBuilt"],
        "TotalBsmtSF": payload_dict["TotalBsmtSF"],
        "LotArea": payload_dict["LotArea"],
        "Neighborhood": payload_dict["Neighborhood"],
        "KitchenQual": payload_dict["KitchenQual"],
        "ExterQual": payload_dict["ExterQual"],
    }

    try:
        if model is None:
            raise RuntimeError("Model pipeline is not loaded.")

        input_df = pd.DataFrame([payload_dict], columns=selected_features)
        raw_pred = model.predict(input_df)
        predicted_price = float(np.asarray(raw_pred).ravel()[0])

        if not np.isfinite(predicted_price) or predicted_price < 0.0:
            raise ValueError(f"Model produced an invalid prediction value: {predicted_price}")

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        rounded_price = round(predicted_price, 2)

        # Update custom Prometheus metrics for Grafana dashboards
        PREDICTION_PRICE_HISTOGRAM.observe(rounded_price)
        PREDICTION_LATENCY_HISTOGRAM.observe(latency_ms)
        for feature_name in numeric_features:
            if feature_name in payload_dict:
                FEATURE_VALUE_GAUGE.labels(feature_name=feature_name).set(
                    float(payload_dict[feature_name])
                )

        drift_flags = _detect_input_drift(payload_dict, reference_stats, drift_threshold)
        sys_metrics = _collect_system_metrics()

        log_prediction_event(
            logger,
            request_id=request_id,
            message="House price prediction completed successfully.",
            metadata={
                "status": "success",
                "http_status": status.HTTP_200_OK,
                "input_summary": input_summary,
                "predicted_price": rounded_price,
                "model_version": model_version,
                "latency_ms": latency_ms,
                "drift_detected": bool(drift_flags),
                "drift_flags": drift_flags,
            },
        )
        log_system_performance_event(
            logger,
            endpoint="/predict",
            message="Recorded system performance metrics for /predict.",
            metadata={
                "request_id": request_id,
                "http_status": status.HTTP_200_OK,
                "latency_ms": latency_ms,
                **sys_metrics,
            },
        )

        return PredictionResponse(
            predicted_price=rounded_price,
            model_version=model_version,
            latency_ms=latency_ms,
        )

    except Exception as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        PREDICTION_ERRORS_COUNTER.labels(
            error_type="internal_error",
            status_code=str(status.HTTP_500_INTERNAL_SERVER_ERROR),
        ).inc()

        sys_metrics = _collect_system_metrics()
        log_prediction_event(
            logger,
            request_id=request_id,
            message="House price prediction failed with internal error.",
            metadata={
                "status": "error",
                "http_status": status.HTTP_500_INTERNAL_SERVER_ERROR,
                "input_summary": input_summary,
                "model_version": model_version,
                "latency_ms": latency_ms,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
            },
            level=logging.ERROR,
        )
        log_system_performance_event(
            logger,
            endpoint="/predict",
            message="Recorded system performance metrics for failed /predict.",
            metadata={
                "request_id": request_id,
                "http_status": status.HTTP_500_INTERNAL_SERVER_ERROR,
                "latency_ms": latency_ms,
                **sys_metrics,
            },
            level=logging.ERROR,
        )

        error_body = ErrorResponse(
            error="InternalServerError",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            request_id=request_id,
            detail="Failed to compute prediction due to an internal error.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=error_body.model_dump(),
            headers={"X-Request-ID": request_id},
        )
