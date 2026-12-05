"""Pydantic schemas for bounded batch audit orchestration endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from backend.app.schemas.audit import AuditHistoryItem, StructuredTurnInput


class BatchRecordInput(BaseModel):
    """Individual item inside a batch audit submission."""

    external_call_id: str | None = Field(default=None, min_length=1, max_length=128)
    transcript: str | None = Field(default=None, max_length=200_000)
    turns: list[StructuredTurnInput] | None = Field(default=None, max_length=5000)
    language: str | None = Field(default=None, min_length=2, max_length=16)


class BatchSubmitRequest(BaseModel):
    """Request body for submitting a batch of transcripts or structured calls."""

    job_type: str = Field(default="BATCH_UPLOAD", min_length=1, max_length=32)
    records: list[BatchRecordInput] = Field(..., min_length=1, max_length=5000)


class BatchJobResponse(BaseModel):
    """Batch job status and progress metrics."""

    id: str
    job_type: str
    total_records: int
    processed_records: int
    duplicate_skipped: int
    violations_found: int
    fail_safe_triggered: int
    status: str
    throughput_cps: float
    metrics_json: dict[str, Any] | None = None
    started_at: datetime
    completed_at: datetime | None = None


class BatchResultsResponse(BaseModel):
    """Batch job metadata plus paginated audit outcomes."""

    job: BatchJobResponse
    items: list[AuditHistoryItem]
    total: int
    limit: int
    offset: int
