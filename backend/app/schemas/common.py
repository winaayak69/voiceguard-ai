"""Shared API error and healthcheck schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Consistent structured error payload returned by exception handlers."""

    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Top-level error envelope."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Service liveness and readiness status without exposing secrets."""

    status: str = Field(..., description="healthy or degraded")
    app_name: str
    environment: str
    database_connected: bool
    policies_loaded: int
    whisper_model_size: str
    whisper_device: str
    whisper_compute_type: str
    llm_mode: str
    llm_provider: str
