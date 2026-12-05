"""Pydantic request and response schemas for single-call audit endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from backend.app.db.models import (
    CallStatus,
    DetectorSource,
    EngineStatus,
    Severity,
    SourceType,
    Verdict,
    ViolationCategory,
)


class StructuredTurnInput(BaseModel):
    """Single conversation turn submitted to /api/v1/audits/structured."""

    speaker: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=20000)
    timestamp_start: float | None = Field(default=None, ge=0.0)
    timestamp_end: float | None = Field(default=None, ge=0.0)


class TranscriptAuditRequest(BaseModel):
    """Request body for auditing a raw text or JSON transcript."""

    external_call_id: str | None = Field(default=None, min_length=1, max_length=128)
    transcript: str = Field(..., min_length=1, max_length=200_000)
    language: str | None = Field(default=None, min_length=2, max_length=16)


class StructuredAuditRequest(BaseModel):
    """Request body for auditing pre-segmented conversation turns."""

    external_call_id: str | None = Field(default=None, min_length=1, max_length=128)
    turns: list[StructuredTurnInput] = Field(..., min_length=1, max_length=5000)
    language: str | None = Field(default=None, min_length=2, max_length=16)


class ViolationResponse(BaseModel):
    """Evidence-grounded policy or invariant violation returned by the API."""

    id: str
    policy_id: str
    category: ViolationCategory | str
    severity: Severity | str
    detector_source: DetectorSource | str
    confidence: float
    turn_index: int | None = None
    speaker: str | None = None
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    evidence_excerpt: str
    explanation: str
    remediation: str | None = None


class AuditEventResponse(BaseModel):
    """Immutable audit lifecycle event."""

    id: str
    event_type: str
    details_json: dict[str, Any] | None = None
    created_at: datetime


class AuditReportResponse(BaseModel):
    """Complete audit report for a single call or transcript."""

    report_id: str
    call_id: str
    external_call_id: str | None = None
    batch_id: str | None = None
    content_hash: str
    source_type: SourceType | str
    audio_filename: str | None = None
    audio_duration_sec: float | None = None
    language: str | None = None
    status: CallStatus | str
    verdict: Verdict
    max_severity: Severity | str
    risk_score: float
    violation_count: int
    stt_status: EngineStatus | str
    rule_engine_status: EngineStatus | str
    llm_engine_status: EngineStatus | str
    failure_reason: str | None = None
    processing_time_ms: float
    summary: str
    raw_transcript: str | None = None
    turns: list[dict[str, Any]] = Field(default_factory=list)
    violations: list[ViolationResponse] = Field(default_factory=list)
    events: list[AuditEventResponse] = Field(default_factory=list)
    is_duplicate: bool = False
    created_at: datetime


class ViolationsListResponse(BaseModel):
    """Focused view of violations and evidence for a specific audit."""

    report_id: str
    call_id: str
    verdict: Verdict
    max_severity: Severity | str
    total_violations: int
    violations: list[ViolationResponse]


class AuditHistoryItem(BaseModel):
    """Summary row for paginated audit history."""

    report_id: str
    call_id: str
    external_call_id: str | None = None
    batch_id: str | None = None
    source_type: str
    audio_filename: str | None = None
    verdict: Verdict
    max_severity: str
    risk_score: float
    violation_count: int
    processing_time_ms: float
    summary: str
    created_at: datetime


class AuditHistoryResponse(BaseModel):
    """Paginated audit history response."""

    items: list[AuditHistoryItem]
    total: int
    limit: int
    offset: int


class SummaryMetricsResponse(BaseModel):
    """Aggregate KPIs across persisted audits."""

    total_calls: int
    total_reports: int
    total_violations: int
    verdict_counts: dict[str, int]
    severity_counts: dict[str, int]
    category_counts: dict[str, int]
    avg_processing_time_ms: float
    duplicate_attempts_blocked: int
