"""Phase 1 tests for SQLite WAL, ORM constraints, controlled writer, and repositories."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from backend.app.db.models import (
    AuditEventType,
    AuditReport,
    BatchStatus,
    Call,
    CallStatus,
    DetectorSource,
    EngineStatus,
    Severity,
    SourceType,
    Verdict,
    Violation,
    ViolationCategory,
    new_uuid,
)
from backend.app.db.repositories import AuditRepository
from backend.app.db.session import DatabaseManager
from backend.app.ingestion.dedup import hash_transcript


def _sample_record(
    idx: int,
    verdict: str = Verdict.PASS.value,
    with_violation: bool = False,
    external_call_id: str | None = None,
    transcript_override: str | None = None,
) -> dict:
    transcript = transcript_override or f"Agent: Welcome caller {idx}.\nCustomer: Thanks!"
    c_hash = hash_transcript(transcript)
    violations = []
    if with_violation:
        violations.append(
            {
                "policy_id": "PRIV-001",
                "category": ViolationCategory.PRIVACY.value,
                "severity": Severity.HIGH.value,
                "detector_source": DetectorSource.RULE.value,
                "confidence": 0.99,
                "turn_index": 0,
                "speaker": "Agent",
                "evidence_excerpt": f"Sensitive excerpt {idx}",
                "explanation": "Simulated policy violation.",
                "remediation": "Redact sensitive data.",
            }
        )
    return {
        "call": {
            "external_call_id": external_call_id,
            "content_hash": c_hash,
            "source_type": SourceType.TRANSCRIPT.value,
            "raw_transcript": transcript,
            "normalized_turns_json": [{"turn_index": 0, "speaker": "Agent", "text": transcript}],
            "status": (
                CallStatus.FAILED_SAFE.value
                if verdict == Verdict.FAIL_SAFE_REVIEW.value
                else CallStatus.COMPLETED.value
            ),
        },
        "report": {
            "verdict": verdict,
            "max_severity": Severity.HIGH.value if with_violation else Severity.NONE.value,
            "risk_score": 80.0 if with_violation else 0.0,
            "violation_count": len(violations),
            "stt_status": EngineStatus.NA.value,
            "rule_engine_status": EngineStatus.OK.value,
            "llm_engine_status": EngineStatus.SKIPPED.value,
            "processing_time_ms": 1.25,
            "summary": f"Audit summary {idx}",
        },
        "violations": violations,
        "events": [
            {
                "event_type": AuditEventType.INGESTED.value,
                "details_json": {"idx": idx},
            }
        ],
    }


def test_sqlite_wal_and_tables_initialized(db_manager: DatabaseManager) -> None:
    inspector = inspect(db_manager.engine)
    tables = set(inspector.get_table_names())
    assert {"calls", "audit_reports", "violations", "audit_events", "batch_jobs"}.issubset(
        tables
    )

    with db_manager.engine.connect() as conn:
        journal_mode = conn.execute(text("PRAGMA journal_mode;")).scalar_one()
        foreign_keys = conn.execute(text("PRAGMA foreign_keys;")).scalar_one()

    assert str(journal_mode).lower() == "wal"
    assert int(foreign_keys) == 1


def test_verdict_check_constraint_allows_only_three_verdicts(
    db_manager: DatabaseManager,
) -> None:
    with pytest.raises(IntegrityError):
        with db_manager.writer.write_session() as session:
            call_id = new_uuid()
            session.add(
                Call(
                    id=call_id,
                    content_hash="a" * 64,
                    source_type=SourceType.TRANSCRIPT.value,
                    status=CallStatus.COMPLETED.value,
                )
            )
            session.add(
                AuditReport(
                    id=new_uuid(),
                    call_id=call_id,
                    verdict="WARN",  # Forbidden: only PASS, FAIL, FAIL_SAFE_REVIEW allowed
                    max_severity=Severity.LOW.value,
                )
            )


def test_violation_requires_nonempty_evidence_excerpt(
    db_manager: DatabaseManager,
) -> None:
    with pytest.raises(IntegrityError):
        with db_manager.writer.write_session() as session:
            call_id = new_uuid()
            report_id = new_uuid()
            session.add(
                Call(
                    id=call_id,
                    content_hash="b" * 64,
                    source_type=SourceType.TRANSCRIPT.value,
                    status=CallStatus.COMPLETED.value,
                )
            )
            session.add(
                AuditReport(
                    id=report_id,
                    call_id=call_id,
                    verdict=Verdict.FAIL.value,
                    max_severity=Severity.HIGH.value,
                    violation_count=1,
                )
            )
            session.add(
                Violation(
                    id=new_uuid(),
                    audit_report_id=report_id,
                    policy_id="PRIV-001",
                    category=ViolationCategory.PRIVACY.value,
                    severity=Severity.HIGH.value,
                    detector_source=DetectorSource.RULE.value,
                    evidence_excerpt="   ",  # Blank excerpt must fail DB invariant
                    explanation="Missing evidence",
                )
            )


def test_repository_deduplication_and_audit_events(repo: AuditRepository) -> None:
    rec = _sample_record(1, verdict=Verdict.FAIL.value, with_violation=True, external_call_id="ext-1")
    saved_call, is_dup = repo.save_audit_or_get_duplicate(
        rec["call"], rec["report"], rec["violations"], rec["events"]
    )
    assert is_dup is False
    assert saved_call.audit_report is not None
    assert saved_call.audit_report.verdict == Verdict.FAIL.value
    assert len(saved_call.audit_report.violations) == 1

    # Resubmission with same transcript (different whitespace) -> duplicate detected
    dup_rec = _sample_record(
        99,
        verdict=Verdict.PASS.value,
        external_call_id="ext-other",
        transcript_override="Agent:   Welcome caller 1.\r\nCustomer: Thanks! ",
    )
    dup_call, is_dup_2 = repo.save_audit_or_get_duplicate(
        dup_rec["call"], dup_rec["report"], dup_rec["violations"], dup_rec["events"]
    )
    assert is_dup_2 is True
    assert dup_call.id == saved_call.id

    repo.record_duplicate_attempt(dup_call.id, "content_hash_match", {"external_call_id": "ext-other"})
    fetched = repo.get_call_with_report(saved_call.id)
    assert fetched is not None
    assert any(e.event_type == AuditEventType.DUPLICATE_REJECTED.value for e in fetched.events)

    metrics = repo.get_summary_metrics()
    assert metrics["total_calls"] == 1
    assert metrics["duplicate_attempts_blocked"] == 1


def test_bulk_save_audits_batched_and_deduplicated(repo: AuditRepository) -> None:
    records = []
    for i in range(250):
        verdict = Verdict.FAIL.value if i % 5 == 0 else Verdict.PASS.value
        if i % 17 == 0:
            verdict = Verdict.FAIL_SAFE_REVIEW.value
        records.append(
            _sample_record(
                i,
                verdict=verdict,
                with_violation=(verdict == Verdict.FAIL.value),
                external_call_id=f"batch-{i}",
            )
        )
    # Inject 10 duplicates within the same batch
    for i in range(10):
        records.append(_sample_record(i, external_call_id=f"batch-{i}-dup"))

    stats = repo.bulk_save_audits(records, batch_size=64)
    assert stats["inserted"] == 250
    assert stats["duplicates_skipped"] == 10

    items, total = repo.list_reports(verdict=Verdict.FAIL.value, limit=20, offset=0)
    assert total > 0
    assert all(r.verdict == Verdict.FAIL.value for r in items)


def test_concurrent_controlled_writer_safety(repo: AuditRepository) -> None:
    def _worker(idx: int) -> tuple[str, bool]:
        # Every 10th index collides intentionally to test concurrent IntegrityError handling
        effective_idx = idx if idx < 60 else idx - 60
        rec = _sample_record(effective_idx, external_call_id=f"conc-{effective_idx}")
        call_obj, is_dup = repo.save_audit_or_get_duplicate(
            rec["call"], rec["report"], rec["violations"], rec["events"]
        )
        return call_obj.id, is_dup

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(80)))

    assert len(results) == 80
    unique_ids = {call_id for call_id, _ in results}
    assert len(unique_ids) == 60
    metrics = repo.get_summary_metrics()
    assert metrics["total_calls"] == 60


def test_batch_job_lifecycle(repo: AuditRepository) -> None:
    job = repo.create_batch_job("SYNTHETIC_100K", 100000)
    assert job.status == BatchStatus.QUEUED.value

    updated = repo.update_batch_job(
        job.id,
        status=BatchStatus.COMPLETED.value,
        processed_records=100000,
        throughput_cps=12500.5,
    )
    assert updated is not None
    assert updated.completed_at is not None
    assert len(repo.list_batch_jobs()) == 1
