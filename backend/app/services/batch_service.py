"""Bounded-memory batch audit orchestration service."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Iterable
from typing import Any

from backend.app.config import Settings
from backend.app.db.models import (
    AuditEventType,
    BatchJob,
    BatchStatus,
    CallStatus,
    EngineStatus,
    Severity,
    SourceType,
    Verdict,
)
from backend.app.db.repositories import AuditRepository
from backend.app.detection.arbiter import VerdictArbiter
from backend.app.detection.invariant_engine import InvariantEngine
from backend.app.detection.llm_detector import LLMVerifier
from backend.app.detection.rule_engine import RuleEngine
from backend.app.ingestion.transcript import ingest_raw_transcript, ingest_structured_turns
from backend.app.schemas.batch import BatchJobResponse, BatchRecordInput

logger = logging.getLogger("voiceguard.batch")


def batch_job_to_response(job: BatchJob) -> BatchJobResponse:
    """Convert an ORM BatchJob to BatchJobResponse."""
    return BatchJobResponse(
        id=job.id,
        job_type=job.job_type,
        total_records=job.total_records,
        processed_records=job.processed_records,
        duplicate_skipped=job.duplicate_skipped,
        violations_found=job.violations_found,
        fail_safe_triggered=job.fail_safe_triggered,
        status=job.status,
        throughput_cps=job.throughput_cps,
        metrics_json=job.metrics_json,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


class BatchService:
    """Processes large call batches in bounded chunks through ControlledSQLiteWriter."""

    def __init__(
        self,
        settings: Settings,
        repo: AuditRepository,
        rule_engine: RuleEngine,
        invariant_engine: InvariantEngine,
        llm_verifier: LLMVerifier,
        arbiter: VerdictArbiter,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.rule_engine = rule_engine
        self.invariant_engine = invariant_engine
        self.llm_verifier = llm_verifier
        self.arbiter = arbiter

    def create_job(self, job_type: str, total_records: int) -> BatchJob:
        """Create a BatchJob record in QUEUED state."""
        return self.repo.create_batch_job(job_type=job_type, total_records=total_records)

    def process_batch_records(
        self,
        job_id: str,
        records: Iterable[BatchRecordInput],
        chunk_size: int | None = None,
    ) -> BatchJobResponse:
        """Stream records in bounded chunks, isolating per-record failures into FAIL_SAFE_REVIEW."""
        effective_chunk = max(1, min(chunk_size or self.settings.sqlite_batch_size, 1000))
        started_wall = time.perf_counter()

        self.repo.update_batch_job(job_id, status=BatchStatus.RUNNING.value)

        processed_total = 0
        duplicates_total = 0
        violations_total = 0
        fail_safe_total = 0
        record_failures_sample: list[dict[str, Any]] = []
        record_failures_count = 0

        try:
            chunk_payloads: list[dict[str, Any]] = []

            for idx, item in enumerate(records):
                payload, failure_entry = self._evaluate_single_record(job_id, idx, item)
                chunk_payloads.append(payload)
                if failure_entry is not None:
                    record_failures_count += 1
                    if len(record_failures_sample) < 100:
                        record_failures_sample.append(failure_entry)

                if len(chunk_payloads) >= effective_chunk:
                    stats = self.repo.bulk_save_audits(
                        chunk_payloads, batch_size=len(chunk_payloads)
                    )
                    processed_total += len(chunk_payloads)
                    duplicates_total += stats["duplicates_skipped"]
                    violations_total += stats["violations_inserted"]
                    fail_safe_total += stats["fail_safe_count"]
                    chunk_payloads = []

                    elapsed = max(time.perf_counter() - started_wall, 1e-6)
                    self.repo.update_batch_job(
                        job_id,
                        processed_records=processed_total,
                        duplicate_skipped=duplicates_total,
                        violations_found=violations_total,
                        fail_safe_triggered=fail_safe_total,
                        throughput_cps=round(processed_total / elapsed, 2),
                    )

            if chunk_payloads:
                stats = self.repo.bulk_save_audits(
                    chunk_payloads, batch_size=len(chunk_payloads)
                )
                processed_total += len(chunk_payloads)
                duplicates_total += stats["duplicates_skipped"]
                violations_total += stats["violations_inserted"]
                fail_safe_total += stats["fail_safe_count"]

            elapsed = max(time.perf_counter() - started_wall, 1e-6)
            throughput = round(processed_total / elapsed, 2)
            updated = self.repo.update_batch_job(
                job_id,
                status=BatchStatus.COMPLETED.value,
                processed_records=processed_total,
                duplicate_skipped=duplicates_total,
                violations_found=violations_total,
                fail_safe_triggered=fail_safe_total,
                throughput_cps=throughput,
                metrics_json={
                    "elapsed_sec": round(elapsed, 4),
                    "chunk_size": effective_chunk,
                    "record_failures_count": record_failures_count,
                    "record_failures_sample": record_failures_sample,
                },
            )
            logger.info(
                "batch_completed job_id=%s processed=%d duplicates=%d violations=%d fail_safe=%d cps=%.2f",
                job_id,
                processed_total,
                duplicates_total,
                violations_total,
                fail_safe_total,
                throughput,
            )
            assert updated is not None
            return batch_job_to_response(updated)

        except Exception as exc:
            logger.error("batch_failed job_id=%s error=%s", job_id, type(exc).__name__)
            self.repo.update_batch_job(
                job_id,
                status=BatchStatus.FAILED.value,
                processed_records=processed_total,
                duplicate_skipped=duplicates_total,
                violations_found=violations_total,
                fail_safe_triggered=fail_safe_total,
                metrics_json={
                    "error": f"Batch execution failed ({type(exc).__name__})",
                    "record_failures_count": record_failures_count,
                    "record_failures_sample": record_failures_sample,
                },
            )
            raise

    def _evaluate_single_record(
        self,
        job_id: str,
        idx: int,
        item: BatchRecordInput,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Evaluate one batch record; convert any per-record error into FAIL_SAFE_REVIEW."""
        started = time.perf_counter()
        try:
            if item.turns:
                ingested = ingest_structured_turns(
                    [t.model_dump() for t in item.turns],
                    language=item.language,
                    settings=self.settings,
                )
            elif item.transcript is not None:
                ingested = ingest_raw_transcript(
                    item.transcript,
                    language=item.language,
                    settings=self.settings,
                )
            else:
                raise ValueError("Batch record must provide either 'transcript' or 'turns'.")

            rule_res = self.rule_engine.evaluate(ingested.turns)
            inv_res = self.invariant_engine.evaluate(ingested.turns)
            llm_res = self.llm_verifier.evaluate(
                ingested.turns, untrusted_envelope=ingested.untrusted_data_envelope
            )
            arbitrated = self.arbiter.arbitrate(
                turns=ingested.turns,
                raw_transcript=ingested.raw_transcript,
                rule_result=rule_res,
                invariant_result=inv_res,
                llm_result=llm_res,
                llm_required=self.settings.llm_required,
                started_monotonic=started,
            )

            return {
                "call": {
                    "external_call_id": item.external_call_id,
                    "batch_id": job_id,
                    "content_hash": ingested.content_hash,
                    "source_type": SourceType.TRANSCRIPT.value,
                    "language": ingested.language,
                    "raw_transcript": ingested.raw_transcript,
                    "normalized_turns_json": [t.model_dump() for t in ingested.turns],
                    "status": (
                        CallStatus.FAILED_SAFE.value
                        if arbitrated.verdict == Verdict.FAIL_SAFE_REVIEW
                        else CallStatus.COMPLETED.value
                    ),
                },
                "report": {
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
                },
                "violations": [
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
                ],
                "events": [
                    {
                        "event_type": (
                            AuditEventType.FAIL_SAFE_TRIGGERED.value
                            if arbitrated.verdict == Verdict.FAIL_SAFE_REVIEW
                            else AuditEventType.DETECTION_COMPLETED.value
                        ),
                        "details_json": {"batch_id": job_id, "record_index": idx},
                    }
                ],
            }, None

        except Exception as exc:
            # Never silently lose a failing record: persist an explicit FAIL_SAFE_REVIEW row
            fallback_hash = hashlib.sha256(
                f"batch_fail_safe:{job_id}:{idx}:{item.external_call_id or ''}".encode("utf-8")
            ).hexdigest()
            reason = f"Record {idx} failed ingestion/detection: {exc}"
            failure_entry = {
                "record_index": idx,
                "external_call_id": item.external_call_id,
                "error": str(exc),
            }
            return {
                "call": {
                    "external_call_id": item.external_call_id,
                    "batch_id": job_id,
                    "content_hash": fallback_hash,
                    "source_type": SourceType.TRANSCRIPT.value,
                    "language": item.language,
                    "raw_transcript": item.transcript or "",
                    "normalized_turns_json": [],
                    "status": CallStatus.FAILED_SAFE.value,
                },
                "report": {
                    "verdict": Verdict.FAIL_SAFE_REVIEW.value,
                    "max_severity": Severity.NONE.value,
                    "risk_score": 50.0,
                    "violation_count": 0,
                    "stt_status": EngineStatus.NA.value,
                    "rule_engine_status": EngineStatus.ERROR.value,
                    "llm_engine_status": EngineStatus.SKIPPED.value,
                    "failure_reason": reason,
                    "processing_time_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "summary": f"Routed to FAIL_SAFE_REVIEW: {reason}",
                },
                "violations": [],
                "events": [
                    {
                        "event_type": AuditEventType.FAIL_SAFE_TRIGGERED.value,
                        "details_json": failure_entry,
                    }
                ],
            }, failure_entry
