"""Structured JSON logging for preprocessing, training, prediction, and system metrics."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.config import resolve_path


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "event": getattr(record, "event", "general"),
            "message": record.getMessage(),
            "metadata": getattr(record, "metadata", {}),
        }
        if record.exc_info:
            log_payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_payload, default=str, ensure_ascii=False)


def get_logger(
    name: str,
    log_file: str | Path = "logs/app.log",
    level: str = "INFO",
) -> logging.Logger:
    """Create or retrieve a structured JSON logger writing to console and logs/app.log."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = JSONFormatter()

    # Console handler (stdout)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # File handler (relative path logs/app.log)
    resolved_log_file = resolve_path(log_file)
    resolved_log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(resolved_log_file, encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    message: str,
    metadata: Optional[Dict[str, Any]] = None,
    level: int = logging.INFO,
) -> None:
    """Emit a structured JSON log entry with custom event and metadata fields."""
    logger.log(
        level,
        message,
        extra={"event": event, "metadata": metadata or {}},
    )


def log_preprocessing_event(
    logger: logging.Logger,
    stage: str,
    message: str,
    metadata: Optional[Dict[str, Any]] = None,
    level: int = logging.INFO,
) -> None:
    """Event 1: Log preprocessing pipeline stages."""
    payload = {"stage": stage, **(metadata or {})}
    log_event(logger, event="preprocessing", message=message, metadata=payload, level=level)


def log_training_event(
    logger: logging.Logger,
    model_name: str,
    message: str,
    metadata: Optional[Dict[str, Any]] = None,
    level: int = logging.INFO,
) -> None:
    """Event 2: Log model training runs, hyperparameters, metrics, and artifacts."""
    payload = {"model_name": model_name, **(metadata or {})}
    log_event(logger, event="model_training", message=message, metadata=payload, level=level)


def log_prediction_event(
    logger: logging.Logger,
    request_id: str,
    message: str,
    metadata: Optional[Dict[str, Any]] = None,
    level: int = logging.INFO,
) -> None:
    """Event 3: Log incoming inference requests, predictions, latency, and drift flags."""
    payload = {"request_id": request_id, **(metadata or {})}
    log_event(logger, event="prediction_request", message=message, metadata=payload, level=level)


def log_system_performance_event(
    logger: logging.Logger,
    endpoint: str,
    message: str,
    metadata: Optional[Dict[str, Any]] = None,
    level: int = logging.INFO,
) -> None:
    """Event 4: Log system & API performance metrics (latency, HTTP status, CPU, memory)."""
    payload = {"endpoint": endpoint, **(metadata or {})}
    log_event(
        logger,
        event="system_performance",
        message=message,
        metadata=payload,
        level=level,
    )
