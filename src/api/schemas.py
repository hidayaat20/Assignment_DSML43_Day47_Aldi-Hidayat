"""Strict Pydantic v2 request and response schemas for the House Price Prediction API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

QualityGrade = Literal["Ex", "Gd", "TA", "Fa", "Po"]


class PredictionRequest(BaseModel):
    """Strict input schema matching the 10 selected features in config/config.yaml."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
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
        },
    )

    # Numeric features (7)
    OverallQual: StrictInt = Field(
        ...,
        ge=1,
        le=10,
        description="Overall material and finish quality rating (1-10).",
    )
    GrLivArea: float = Field(
        ...,
        gt=0.0,
        le=20000.0,
        allow_inf_nan=False,
        description="Above grade (ground) living area in square feet.",
    )
    GarageCars: StrictInt = Field(
        ...,
        ge=0,
        le=10,
        description="Size of garage in car capacity.",
    )
    TotalBsmtSF: float = Field(
        ...,
        ge=0.0,
        le=20000.0,
        allow_inf_nan=False,
        description="Total square feet of basement area.",
    )
    FullBath: StrictInt = Field(
        ...,
        ge=0,
        le=10,
        description="Full bathrooms above grade.",
    )
    YearBuilt: StrictInt = Field(
        ...,
        ge=1800,
        le=2030,
        description="Original construction year.",
    )
    LotArea: float = Field(
        ...,
        gt=0.0,
        le=500000.0,
        allow_inf_nan=False,
        description="Lot size in square feet.",
    )

    # Categorical features (3)
    Neighborhood: StrictStr = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Physical location within Ames city limits (e.g., CollgCr, NAmes).",
    )
    KitchenQual: QualityGrade = Field(
        ...,
        description="Kitchen quality grade (Ex, Gd, TA, Fa, Po).",
    )
    ExterQual: QualityGrade = Field(
        ...,
        description="Exterior material quality grade (Ex, Gd, TA, Fa, Po).",
    )

    @field_validator("GrLivArea", "TotalBsmtSF", "LotArea", mode="before")
    @classmethod
    def reject_bool_and_non_numeric(cls, value: Any) -> Any:
        """Reject boolean and non-numeric values before float validation."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Value must be a finite numeric (int or float), not boolean or string.")
        if not math.isfinite(float(value)):
            raise ValueError("Value must be finite (no NaN or Infinity).")
        return float(value)

    @field_validator("Neighborhood")
    @classmethod
    def validate_neighborhood(cls, value: str) -> str:
        """Ensure Neighborhood is a non-empty alphabetic/alphanumeric identifier."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Neighborhood must not be empty or whitespace.")
        if cleaned.isdigit():
            raise ValueError("Neighborhood must be a valid neighborhood code, not purely numeric.")
        return cleaned


class PredictionResponse(BaseModel):
    """Structured prediction response payload."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "predicted_price": 208500.0,
                "model_version": "gradient_boosting-v1.0.0-e375437a",
                "latency_ms": 8.42,
            }
        },
    )

    predicted_price: float = Field(
        ...,
        ge=0.0,
        description="Predicted house sale price in USD.",
    )
    model_version: str = Field(
        ...,
        min_length=1,
        description="Version identifier of the loaded ML model.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end prediction latency in milliseconds.",
    )


class HealthResponse(BaseModel):
    """Service health and loaded model status."""

    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., description="Overall service health status.")
    model_loaded: bool = Field(..., description="Whether the ML pipeline is loaded in memory.")
    model_name: str = Field(..., description="Active model algorithm name.")
    model_version: str = Field(..., description="Active model version identifier.")
    project_version: str = Field(..., description="Application version from config.yaml.")


class ErrorResponse(BaseModel):
    """Structured JSON error payload for 4xx/5xx API responses."""

    error: str = Field(..., description="Short machine-readable error category.")
    status_code: int = Field(..., description="HTTP status code.")
    request_id: str = Field(..., description="Correlation ID for tracing in structured logs.")
    detail: Any = Field(..., description="Detailed error information.")
