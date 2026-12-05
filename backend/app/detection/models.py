"""Domain models for Phase 3 policy registry, detection findings, and verdict arbitration."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.app.db.models import (
    DetectorSource,
    EngineStatus,
    Severity,
    Verdict,
    ViolationCategory,
)


class PolicyExamples(BaseModel):
    """Illustrative violating and compliant examples for documentation/review."""

    violating: list[str] = Field(default_factory=list)
    compliant: list[str] = Field(default_factory=list)


class DetectionCriteria(BaseModel):
    """Structured detection criteria loaded from YAML policy definitions."""

    patterns: list[str] = Field(default_factory=list)
    negative_patterns: list[str] = Field(default_factory=list)
    validator: Literal["luhn"] | None = None
    invariant_rule: str | None = None
    remediation: str = ""


class PolicyDefinition(BaseModel):
    """Validated policy specification loaded from policies/*.yaml."""

    id: str = Field(..., min_length=3, max_length=64)
    name: str = Field(..., min_length=3, max_length=160)
    category: ViolationCategory
    description: str = Field(..., min_length=5)
    severity: Severity
    detector_type: Literal["rule", "invariant"] = "rule"
    speaker_scope: Literal["any", "Agent", "Customer"] = "any"
    detection_criteria: DetectionCriteria
    examples: PolicyExamples = Field(default_factory=PolicyExamples)

    def compiled_patterns(self) -> list[re.Pattern[str]]:
        return [re.compile(p, re.IGNORECASE) for p in self.detection_criteria.patterns]

    def compiled_negative_patterns(self) -> list[re.Pattern[str]]:
        return [re.compile(p, re.IGNORECASE) for p in self.detection_criteria.negative_patterns]


class ViolationFinding(BaseModel):
    """A single candidate or confirmed violation grounded in transcript evidence."""

    policy_id: str = Field(..., min_length=1, max_length=64)
    category: ViolationCategory
    severity: Severity
    detector_source: DetectorSource
    turn_index: int | None = Field(default=None, ge=0)
    speaker: str | None = None
    timestamp_start: float | None = Field(default=None, ge=0.0)
    timestamp_end: float | None = Field(default=None, ge=0.0)
    evidence_excerpt: str
    explanation: str = Field(..., min_length=1)
    remediation: str = ""
    # For deterministic rules/invariants this is 1.0 (match indicator);
    # for LLM findings any model indicator is uncalibrated and must not be
    # treated as a calibrated statistical probability.
    signal_strength: float = Field(default=1.0, ge=0.0, le=1.0)


class DetectorStageResult(BaseModel):
    """Execution outcome from an independent detection stage."""

    detector_source: DetectorSource
    status: EngineStatus
    findings: list[ViolationFinding] = Field(default_factory=list)
    inconclusive: bool = False
    error_reason: str | None = None
    notes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMFindingPayload(BaseModel):
    """Strict schema for each finding returned by the optional LLM verifier."""

    policy_id: str = Field(..., min_length=1, max_length=64)
    category: ViolationCategory
    severity: Severity
    turn_index: int = Field(..., ge=0)
    evidence_excerpt: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    remediation: str = ""

    @field_validator("severity")
    @classmethod
    def _reject_none_severity(cls, value: Severity) -> Severity:
        if value == Severity.NONE:
            raise ValueError("Finding severity cannot be NONE")
        return value


class LLMResponseSchema(BaseModel):
    """Strict Pydantic schema enforced on raw LLM JSON responses."""

    inconclusive: bool = False
    findings: list[LLMFindingPayload] = Field(default_factory=list)
    summary: str = ""


class ArbitratedAuditResult(BaseModel):
    """Final deterministic verdict and evidence-backed report payload."""

    verdict: Verdict
    max_severity: Severity
    risk_score: float = Field(..., ge=0.0, le=100.0)
    violations: list[ViolationFinding] = Field(default_factory=list)
    rejected_ungrounded_findings: list[dict[str, Any]] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    stt_status: EngineStatus = EngineStatus.NA
    rule_engine_status: EngineStatus = EngineStatus.OK
    invariant_engine_status: EngineStatus = EngineStatus.OK
    llm_engine_status: EngineStatus = EngineStatus.SKIPPED
    failure_reason: str | None = None
    summary: str
    processing_time_ms: float = Field(default=0.0, ge=0.0)
