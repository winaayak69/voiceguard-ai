"""Single-call audit orchestration service connecting ingestion, detection, and persistence."""

from __future__ import annotations

import logging
import ntpath
import posixpath
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from backend.app.config import Settings
from backend.app.db.models import (
    AuditEventType,
    Call,
    CallStatus,
    EngineStatus,
    SourceType,
    Verdict,
)
from backend.app.db.repositories import AuditRepository
from backend.app.detection.arbiter import VerdictArbiter
from backend.app.detection.invariant_engine import InvariantEngine
from backend.app.detection.llm_detector import LLMVerifier
from backend.app.detection.models import ArbitratedAuditResult, DetectorStageResult
from backend.app.detection.policy_loader import PolicyRegistry
from backend.app.detection.rule_engine import RuleEngine
from backend.app.ingestion.audio import validate_audio_bytes
from backend.app.ingestion.dedup import hash_audio_bytes
from backend.app.ingestion.models import (
    AudioValidationError,
    ConversationTurn,
    STTResult,
    TranscriptIngestionResult,
)
from backend.app.ingestion.stt import FasterWhisperService
from backend.app.ingestion.transcript import ingest_raw_transcript, ingest_structured_turns
from backend.app.schemas.audit import (
    AuditEventResponse,
    AuditHistoryItem,
    AuditReportResponse,
    StructuredTurnInput,
    ViolationResponse,
)

logger = logging.getLogger("voiceguard.audit")

_ALLOWED_AUDIO_MIME_PREFIXES = ("audio/",)
_ALLOWED_EXACT_MIMES = frozenset(
    {
        "application/ogg",
        "application/x-ogg",
        "application/octet-stream",
        "binary/octet-stream",
        "video/mp4",
    }
)


class DatabaseUnavailableError(RuntimeError):
    """Raised when database persistence fails so no false PASS can ever be returned."""


def sanitize_upload_filename(raw_filename: str | None) -> str:
    """Validate and strip directory components to prevent path traversal."""
    if not raw_filename or "\x00" in raw_filename:
        raise AudioValidationError("Invalid audio filename.", code="INVALID_FILENAME")
    if ".." in raw_filename.replace("\\", "/").split("/"):
        raise AudioValidationError("Unsafe path traversal in filename.", code="UNSAFE_FILENAME")
    # Strip both Windows and POSIX directory components
    base = ntpath.basename(posixpath.basename(raw_filename)).strip()
    if not base or base in {".", ".."}:
        raise AudioValidationError("Audio filename cannot be empty.", code="INVALID_FILENAME")
    return base


def validate_audio_mime_type(content_type: str | None) -> None:
    """Reject blatantly non-audio MIME types while allowing standard audio & generic binary uploads."""
    if not content_type:
        return
    mime = content_type.split(";", 1)[0].strip().lower()
    if not mime:
        return
    if mime.startswith(_ALLOWED_AUDIO_MIME_PREFIXES) or mime in _ALLOWED_EXACT_MIMES:
        return
    raise AudioValidationError(
        f"Unsupported MIME type '{mime}' for audio upload.",
        code="UNSUPPORTED_MIME_TYPE",
    )


def call_to_report_response(call: Call, is_duplicate: bool = False) -> AuditReportResponse:
    """Map an ORM Call + AuditReport + Violations + AuditEvents to AuditReportResponse."""
    report = call.audit_report
    if report is None:
        raise DatabaseUnavailableError(f"Call '{call.id}' is missing its AuditReport.")

    violations = [
        ViolationResponse(
            id=v.id,
            policy_id=v.policy_id,
            category=v.category,
            severity=v.severity,
            detector_source=v.detector_source,
            confidence=v.confidence,
            turn_index=v.turn_index,
            speaker=v.speaker,
            timestamp_start=v.timestamp_start,
            timestamp_end=v.timestamp_end,
            evidence_excerpt=v.evidence_excerpt,
            explanation=v.explanation,
            remediation=v.remediation,
        )
        for v in report.violations
    ]
    events = [
        AuditEventResponse(
            id=e.id,
            event_type=e.event_type,
            details_json=e.details_json,
            created_at=e.created_at,
        )
        for e in call.events
    ]
    return AuditReportResponse(
        report_id=report.id,
        call_id=call.id,
        external_call_id=call.external_call_id,
        batch_id=call.batch_id,
        content_hash=call.content_hash,
        source_type=call.source_type,
        audio_filename=call.audio_filename,
        audio_duration_sec=call.audio_duration_sec,
        language=call.language,
        status=call.status,
        verdict=Verdict(report.verdict),
        max_severity=report.max_severity,
        risk_score=report.risk_score,
        violation_count=report.violation_count,
        stt_status=report.stt_status,
        rule_engine_status=report.rule_engine_status,
        llm_engine_status=report.llm_engine_status,
        failure_reason=report.failure_reason,
        processing_time_ms=report.processing_time_ms,
        summary=report.summary,
        raw_transcript=call.raw_transcript,
        turns=call.normalized_turns_json or [],
        violations=violations,
        events=events,
        is_duplicate=is_duplicate,
        created_at=report.created_at,
    )


def report_to_history_item(report: Any) -> AuditHistoryItem:
    """Map an ORM AuditReport (with joined Call) to an AuditHistoryItem."""
    call = report.call
    return AuditHistoryItem(
        report_id=report.id,
        call_id=report.call_id,
        external_call_id=call.external_call_id if call else None,
        batch_id=call.batch_id if call else None,
        source_type=call.source_type if call else "unknown",
        audio_filename=call.audio_filename if call else None,
        verdict=Verdict(report.verdict),
        max_severity=report.max_severity,
        risk_score=report.risk_score,
        violation_count=report.violation_count,
        processing_time_ms=report.processing_time_ms,
        summary=report.summary,
        created_at=report.created_at,
    )


class AuditService:
    """Coordinates ingestion, STT, deterministic & LLM detection, arbitration, and persistence."""

    def __init__(
        self,
        settings: Settings,
        repo: AuditRepository,
        registry: PolicyRegistry,
        stt_service: FasterWhisperService,
        rule_engine: RuleEngine,
        invariant_engine: InvariantEngine,
        llm_verifier: LLMVerifier,
        arbiter: VerdictArbiter,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.registry = registry
        self.stt_service = stt_service
        self.rule_engine = rule_engine
        self.invariant_engine = invariant_engine
        self.llm_verifier = llm_verifier
        self.arbiter = arbiter

    def audit_transcript(
        self,
        transcript: str,
        external_call_id: str | None = None,
        language: str | None = None,
    ) -> AuditReportResponse:
        """Ingest, deduplicate, evaluate, and persist a raw text or JSON transcript."""
        started = time.perf_counter()
        ingested = ingest_raw_transcript(transcript, language=language, settings=self.settings)
        return self._run_text_pipeline(
            ingested=ingested,
            source_type=SourceType.TRANSCRIPT,
            external_call_id=external_call_id,
            started=started,
        )

    def audit_structured_turns(
        self,
        turns: Sequence[StructuredTurnInput],
        external_call_id: str | None = None,
        language: str | None = None,
    ) -> AuditReportResponse:
        """Ingest, deduplicate, evaluate, and persist pre-segmented conversation turns."""
        started = time.perf_counter()
        turn_dicts = [t.model_dump() for t in turns]
        ingested = ingest_structured_turns(turn_dicts, language=language, settings=self.settings)
        return self._run_text_pipeline(
            ingested=ingested,
            source_type=SourceType.TRANSCRIPT,
            external_call_id=external_call_id,
            started=started,
        )

    def audit_audio_bytes(
        self,
        data: bytes,
        filename: str | None,
        content_type: str | None = None,
        external_call_id: str | None = None,
        language: str | None = None,
    ) -> AuditReportResponse:
        """Validate audio upload, deduplicate, transcribe via Faster-Whisper, detect, and persist."""
        started = time.perf_counter()
        safe_filename = sanitize_upload_filename(filename)
        validate_audio_mime_type(content_type)

        staging_dir = self.settings.upload_dir / "_staging"
        validation_res, staged_path = validate_audio_bytes(
            data=data,
            filename=safe_filename,
            temp_dir=staging_dir,
            settings=self.settings,
        )

        try:
            # Check deduplication before expensive STT
            dup_call = self._check_duplicate(
                content_hash=validation_res.content_hash,
                external_call_id=external_call_id,
                source_label="audio",
            )
            if dup_call is not None:
                return call_to_report_response(dup_call, is_duplicate=True)

            stt_res = self.stt_service.transcribe_file(
                staged_path,
                language=language,
                audio_duration_sec=validation_res.duration_sec,
            )

            if stt_res.is_safe_to_pass and stt_res.turns:
                ingested = ingest_structured_turns(
                    [t.model_dump() for t in stt_res.turns],
                    raw_transcript_override=stt_res.raw_transcript,
                    language=stt_res.language or language,
                    settings=self.settings,
                )
                arbitrated = self._run_detectors(
                    turns=ingested.turns,
                    raw_transcript=ingested.raw_transcript,
                    untrusted_envelope=ingested.untrusted_data_envelope,
                    stt_result=stt_res,
                    started=started,
                )
                raw_transcript = ingested.raw_transcript
                turns_json = [t.model_dump() for t in ingested.turns]
                extra_events = [
                    {
                        "event_type": AuditEventType.STT_COMPLETED.value,
                        "details_json": {
                            "model_size": stt_res.model_size,
                            "language": stt_res.language,
                            "segment_count": len(stt_res.turns),
                        },
                    }
                ]
            else:
                # STT failed, timed out, or produced empty audio -> FAIL_SAFE_REVIEW
                arbitrated = self.arbiter.arbitrate(
                    turns=[],
                    raw_transcript="",
                    rule_result=DetectorStageResult(
                        detector_source="RULE",
                        status=EngineStatus.SKIPPED,
                    ),
                    invariant_result=DetectorStageResult(
                        detector_source="INVARIANT",
                        status=EngineStatus.SKIPPED,
                    ),
                    llm_result=DetectorStageResult(
                        detector_source="LLM",
                        status=EngineStatus.SKIPPED,
                    ),
                    stt_result=stt_res,
                    llm_required=self.settings.llm_required,
                    started_monotonic=started,
                )
                raw_transcript = stt_res.raw_transcript or ""
                turns_json = []
                extra_events = []

            return self._persist_audit(
                content_hash=validation_res.content_hash,
                external_call_id=external_call_id,
                source_type=SourceType.AUDIO,
                audio_filename=validation_res.filename,
                audio_duration_sec=validation_res.duration_sec,
                language=stt_res.language or language,
                raw_transcript=raw_transcript,
                turns_json=turns_json,
                arbitrated=arbitrated,
                extra_events=extra_events,
                injection_signals=[],
            )
        finally:
            if staged_path.exists():
                staged_path.unlink(missing_ok=True)

    def _run_text_pipeline(
        self,
        ingested: TranscriptIngestionResult,
        source_type: SourceType,
        external_call_id: str | None,
        started: float,
    ) -> AuditReportResponse:
        dup_call = self._check_duplicate(
            content_hash=ingested.content_hash,
            external_call_id=external_call_id,
            source_label=source_type.value,
        )
        if dup_call is not None:
            return call_to_report_response(dup_call, is_duplicate=True)

        arbitrated = self._run_detectors(
            turns=ingested.turns,
            raw_transcript=ingested.raw_transcript,
            untrusted_envelope=ingested.untrusted_data_envelope,
            stt_result=None,
            started=started,
        )
        return self._persist_audit(
            content_hash=ingested.content_hash,
            external_call_id=external_call_id,
            source_type=source_type,
            audio_filename=None,
            audio_duration_sec=None,
            language=ingested.language,
            raw_transcript=ingested.raw_transcript,
            turns_json=[t.model_dump() for t in ingested.turns],
            arbitrated=arbitrated,
            extra_events=[],
            injection_signals=ingested.injection_signals_detected,
        )

    def _check_duplicate(
        self,
        content_hash: str,
        external_call_id: str | None,
        source_label: str,
    ) -> Call | None:
        try:
            existing = self.repo.find_duplicate_call(content_hash, external_call_id)
            if existing is not None:
                self.repo.record_duplicate_attempt(
                    existing.id,
                    reason="duplicate_submission",
                    details={"source": source_label, "external_call_id": external_call_id},
                )
                logger.info(
                    "duplicate_call_blocked call_id=%s source=%s",
                    existing.id,
                    source_label,
                )
            return existing
        except SQLAlchemyError as exc:
            raise DatabaseUnavailableError("Database read failed during deduplication check.") from exc

    def _run_detectors(
        self,
        turns: Sequence[ConversationTurn],
        raw_transcript: str,
        untrusted_envelope: str,
        stt_result: STTResult | None,
        started: float,
    ) -> ArbitratedAuditResult:
        rule_res = self.rule_engine.evaluate(turns)
        inv_res = self.invariant_engine.evaluate(turns)
        llm_res = self.llm_verifier.evaluate(turns, untrusted_envelope=untrusted_envelope)
        return self.arbiter.arbitrate(
            turns=turns,
            raw_transcript=raw_transcript,
            rule_result=rule_res,
            invariant_result=inv_res,
            llm_result=llm_res,
            stt_result=stt_result,
            llm_required=self.settings.llm_required,
            started_monotonic=started,
        )

    def _persist_audit(
        self,
        content_hash: str,
        external_call_id: str | None,
        source_type: SourceType,
        audio_filename: str | None,
        audio_duration_sec: float | None,
        language: str | None,
        raw_transcript: str,
        turns_json: list[dict[str, Any]],
        arbitrated: ArbitratedAuditResult,
        extra_events: list[dict[str, Any]],
        injection_signals: list[str],
    ) -> AuditReportResponse:
        call_status = (
            CallStatus.FAILED_SAFE.value
            if arbitrated.verdict == Verdict.FAIL_SAFE_REVIEW
            else CallStatus.COMPLETED.value
        )
        events_data: list[dict[str, Any]] = [
            {
                "event_type": AuditEventType.INGESTED.value,
                "details_json": {
                    "source_type": source_type.value,
                    "injection_signals_count": len(injection_signals),
                },
            },
            *extra_events,
            {
                "event_type": (
                    AuditEventType.FAIL_SAFE_TRIGGERED.value
                    if arbitrated.verdict == Verdict.FAIL_SAFE_REVIEW
                    else AuditEventType.DETECTION_COMPLETED.value
                ),
                "details_json": {
                    "verdict": arbitrated.verdict.value,
                    "max_severity": arbitrated.max_severity.value,
                    "violation_count": len(arbitrated.violations),
                    "disagreements": arbitrated.disagreements,
                },
            },
        ]

        call_data = {
            "external_call_id": external_call_id,
            "content_hash": content_hash,
            "source_type": source_type.value,
            "audio_filename": audio_filename,
            "audio_duration_sec": audio_duration_sec,
            "language": language,
            "raw_transcript": raw_transcript,
            "normalized_turns_json": turns_json,
            "status": call_status,
        }
        report_data = {
            "verdict": arbitrated.verdict.value,
            "max_severity": arbitrated.max_severity.value,
            "risk_score": arbitrated.risk_score,
            "violation_count": len(arbitrated.violations),
            "stt_status": arbitrated.stt_status.value,
            "rule_engine_status": arbitrated.rule_engine_status.value,
            "llm_engine_status": arbitrated.llm_engine_status.value,
            "failure_reason": arbitrated.failure_reason,
            "processing_time_ms": arbitrated.processing_time_ms,
            "summary": arbitrated.summary,
        }
        violations_data = [
            {
                "policy_id": v.policy_id,
                "category": v.category.value,
                "severity": v.severity.value,
                "detector_source": v.detector_source.value,
                "confidence": v.signal_strength,
                "turn_index": v.turn_index,
                "speaker": v.speaker,
                "timestamp_start": v.timestamp_start,
                "timestamp_end": v.timestamp_end,
                "evidence_excerpt": v.evidence_excerpt,
                "explanation": v.explanation,
                "remediation": v.remediation,
            }
            for v in arbitrated.violations
        ]

        try:
            saved_call, is_dup = self.repo.save_audit_or_get_duplicate(
                call_data=call_data,
                report_data=report_data,
                violations_data=violations_data,
                events_data=events_data,
            )
            if is_dup:
                self.repo.record_duplicate_attempt(
                    saved_call.id,
                    reason="concurrent_duplicate_resolved",
                    details={"external_call_id": external_call_id},
                )
        except SQLAlchemyError as exc:
            raise DatabaseUnavailableError("Failed to persist audit report to database.") from exc

        logger.info(
            "audit_completed call_id=%s verdict=%s severity=%s violations=%d duplicate=%s ms=%.2f",
            saved_call.id,
            arbitrated.verdict.value,
            arbitrated.max_severity.value,
            len(arbitrated.violations),
            is_dup,
            arbitrated.processing_time_ms,
        )
        return call_to_report_response(saved_call, is_duplicate=is_dup)

    def get_audit(self, audit_id: str) -> AuditReportResponse | None:
        """Fetch an audit report by either report_id or call_id."""
        try:
            report = self.repo.get_report_by_id(audit_id)
            if report is not None:
                call = self.repo.get_call_with_report(report.call_id)
                if call is not None:
                    return call_to_report_response(call, is_duplicate=False)
            call = self.repo.get_call_with_report(audit_id)
            if call is not None and call.audit_report is not None:
                return call_to_report_response(call, is_duplicate=False)
            return None
        except SQLAlchemyError as exc:
            raise DatabaseUnavailableError("Failed to retrieve audit report.") from exc
