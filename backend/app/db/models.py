"""SQLAlchemy ORM models and domain enumerations for VoiceGuard AI."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    """Return a fresh UUID4 string."""
    return str(uuid.uuid4())


class Verdict(str, Enum):
    """Exact three final audit verdicts permitted by VoiceGuard AI."""

    PASS = "PASS"
    FAIL = "FAIL"
    FAIL_SAFE_REVIEW = "FAIL_SAFE_REVIEW"


class CallStatus(str, Enum):
    """Lifecycle status of an ingested call record."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED_SAFE = "FAILED_SAFE"


class SourceType(str, Enum):
    """Origin of the audited conversation."""

    AUDIO = "audio"
    TRANSCRIPT = "transcript"
    SYNTHETIC = "synthetic"


class Severity(str, Enum):
    """Violation and report severity levels ordered from lowest to highest."""

    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_RANK: dict[str, int] = {
    Severity.NONE.value: 0,
    Severity.LOW.value: 1,
    Severity.MEDIUM.value: 2,
    Severity.HIGH.value: 3,
    Severity.CRITICAL.value: 4,
}


class ViolationCategory(str, Enum):
    """Policy violation categories."""

    PRIVACY = "PRIVACY"
    AUTHENTICATION = "AUTHENTICATION"
    FINANCIAL_SAFETY = "FINANCIAL_SAFETY"
    ACCURACY_FABRICATION = "ACCURACY_FABRICATION"
    PROFESSIONAL_CONDUCT = "PROFESSIONAL_CONDUCT"
    COMPLIANCE = "COMPLIANCE"


class DetectorSource(str, Enum):
    """Subsystem that produced a violation finding."""

    RULE = "RULE"
    INVARIANT = "INVARIANT"
    LLM = "LLM"


class EngineStatus(str, Enum):
    """Execution outcome of an individual pipeline stage."""

    OK = "OK"
    SKIPPED = "SKIPPED"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"
    NA = "N/A"


class BatchStatus(str, Enum):
    """Lifecycle status of a batch or synthetic benchmark job."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class AuditEventType(str, Enum):
    """Immutable audit trail event types."""

    INGESTED = "INGESTED"
    DUPLICATE_REJECTED = "DUPLICATE_REJECTED"
    STT_COMPLETED = "STT_COMPLETED"
    DETECTION_COMPLETED = "DETECTION_COMPLETED"
    FAIL_SAFE_TRIGGERED = "FAIL_SAFE_TRIGGERED"


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Call(Base):
    """Represents a single voice-agent call or transcript submitted for audit."""

    __tablename__ = "calls"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    external_call_id: Mapped[str | None] = mapped_column(
        String(128), unique=True, nullable=True, index=True
    )
    batch_id: Mapped[str | None] = mapped_column(
        String(36), nullable=True, index=True
    )
    content_hash: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)
    audio_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    audio_duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    raw_transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    normalized_turns_json: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSON, nullable=True
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=CallStatus.PENDING.value, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    audit_report: Mapped[AuditReport | None] = relationship(
        back_populates="call",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    events: Mapped[list[AuditEvent]] = relationship(
        back_populates="call",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AuditEvent.created_at",
    )


class AuditReport(Base):
    """Evidence-backed safety & invariant verification outcome for a call."""

    __tablename__ = "audit_reports"
    __table_args__ = (
        CheckConstraint(
            "verdict IN ('PASS', 'FAIL', 'FAIL_SAFE_REVIEW')",
            name="ck_audit_report_verdict",
        ),
        Index(
            "ix_audit_reports_verdict_severity_created",
            "verdict",
            "max_severity",
            "created_at",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    call_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("calls.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    verdict: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    max_severity: Mapped[str] = mapped_column(
        String(16), nullable=False, default=Severity.NONE.value, index=True
    )
    risk_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    violation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    stt_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=EngineStatus.NA.value
    )
    rule_engine_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=EngineStatus.OK.value
    )
    llm_engine_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=EngineStatus.SKIPPED.value
    )
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )

    call: Mapped[Call] = relationship(back_populates="audit_report")
    violations: Mapped[list[Violation]] = relationship(
        back_populates="audit_report",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Violation(Base):
    """Individual policy or invariant violation grounded in conversation evidence."""

    __tablename__ = "violations"
    __table_args__ = (
        CheckConstraint(
            "length(trim(evidence_excerpt)) > 0",
            name="ck_violation_evidence_nonempty",
        ),
        Index(
            "ix_violations_cat_sev_policy",
            "category",
            "severity",
            "policy_id",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    audit_report_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("audit_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    policy_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    detector_source: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    turn_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    speaker: Mapped[str | None] = mapped_column(String(64), nullable=True)
    timestamp_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    timestamp_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    evidence_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    remediation: Mapped[str | None] = mapped_column(Text, nullable=True)

    audit_report: Mapped[AuditReport] = relationship(back_populates="violations")


class AuditEvent(Base):
    """Append-only operational audit event for traceability and duplicate logs."""

    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    call_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("calls.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    details_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )

    call: Mapped[Call] = relationship(back_populates="events")


class BatchJob(Base):
    """Tracks bulk audit or 100,000-record synthetic benchmark runs."""

    __tablename__ = "batch_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_skipped: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    violations_found: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fail_safe_triggered: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=BatchStatus.QUEUED.value, index=True
    )
    throughput_cps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
