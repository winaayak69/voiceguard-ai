"""Domain models and exceptions for Phase 2 ingestion and STT."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.app.db.models import EngineStatus, Verdict


class IngestionError(ValueError):
    """Base error for invalid or rejected audio/transcript inputs."""


class AudioValidationError(IngestionError):
    """Raised when an uploaded audio file fails extension, format, size, or duration checks."""

    def __init__(self, reason: str, code: str = "INVALID_AUDIO") -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


class TranscriptValidationError(IngestionError):
    """Raised when a submitted transcript is empty, malformed, or exceeds bounds."""

    def __init__(self, reason: str, code: str = "INVALID_TRANSCRIPT") -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


class ConversationTurn(BaseModel):
    """Normalized turn in a voice-agent conversation with optional timestamps."""

    turn_index: int = Field(..., ge=0)
    speaker: str = Field(default="unknown", min_length=1, max_length=64)
    text: str = Field(..., min_length=1)
    raw_text: str = Field(..., min_length=1)
    timestamp_start: float | None = Field(default=None, ge=0.0)
    timestamp_end: float | None = Field(default=None, ge=0.0)


class AudioValidationResult(BaseModel):
    """Metadata produced after validating an uploaded audio file."""

    filename: str
    extension: str
    detected_format: str
    size_bytes: int = Field(..., gt=0)
    duration_sec: float = Field(..., gt=0.0)
    content_hash: str
    sample_rate: int | None = None
    channels: int | None = None


class TranscriptIngestionResult(BaseModel):
    """Normalized, untrusted-input-fenced transcript payload preserving raw evidence."""

    raw_transcript: str
    normalized_transcript: str
    turns: list[ConversationTurn]
    content_hash: str
    language: str | None = None
    injection_signals_detected: list[str] = Field(default_factory=list)
    untrusted_data_envelope: str


class STTResult(BaseModel):
    """Result of Faster-Whisper speech-to-text transcription with fail-safe metadata."""

    status: EngineStatus
    verdict_hint: Verdict | None = None
    language: str | None = None
    duration_sec: float | None = None
    raw_transcript: str = ""
    turns: list[ConversationTurn] = Field(default_factory=list)
    model_size: str
    error_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_safe_to_pass(self) -> bool:
        """Failed or incomplete STT must never allow a PASS verdict."""
        return self.status == EngineStatus.OK and self.verdict_hint != Verdict.FAIL_SAFE_REVIEW
