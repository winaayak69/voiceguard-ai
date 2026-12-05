"""Repository layer for race-safe deduplication, persistence, and metrics queries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload, selectinload

from backend.app.db.models import (
    AuditEvent,
    AuditEventType,
    AuditReport,
    BatchJob,
    BatchStatus,
    Call,
    Verdict,
    Violation,
    new_uuid,
    utc_now,
)
from backend.app.db.session import DatabaseManager


class AuditRepository:
    """Encapsulates all read and controlled-write operations on the audit store."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _load_call_query():
        return select(Call).options(
            joinedload(Call.audit_report).selectinload(AuditReport.violations),
            selectinload(Call.events),
        )

    def find_duplicate_call(
        self,
        content_hash: str,
        external_call_id: str | None = None,
    ) -> Call | None:
        """Return an existing Call if content_hash or external_call_id matches."""
        with self.db.read_session() as session:
            return self._find_duplicate_in_session(session, content_hash, external_call_id)

    def _find_duplicate_in_session(
        self,
        session: Session,
        content_hash: str,
        external_call_id: str | None = None,
    ) -> Call | None:
        if external_call_id:
            condition = or_(
                Call.content_hash == content_hash,
                Call.external_call_id == external_call_id,
            )
        else:
            condition = Call.content_hash == content_hash
        stmt = self._load_call_query().where(condition)
        return session.execute(stmt).unique().scalar_one_or_none()

    def get_call_with_report(self, call_id: str) -> Call | None:
        """Fetch a Call along with its AuditReport, Violations, and AuditEvents."""
        with self.db.read_session() as session:
            stmt = self._load_call_query().where(Call.id == call_id)
            return session.execute(stmt).unique().scalar_one_or_none()

    def get_report_by_id(self, report_id: str) -> AuditReport | None:
        """Fetch an AuditReport with its Violations and parent Call."""
        with self.db.read_session() as session:
            stmt = (
                select(AuditReport)
                .options(
                    joinedload(AuditReport.call),
                    selectinload(AuditReport.violations),
                )
                .where(AuditReport.id == report_id)
            )
            return session.execute(stmt).unique().scalar_one_or_none()

    def list_reports(
        self,
        verdict: str | None = None,
        severity: str | None = None,
        category: str | None = None,
        search: str | None = None,
        batch_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AuditReport], int]:
        """Return paginated AuditReports matching optional filters and total count."""
        with self.db.read_session() as session:
            base = select(AuditReport).join(Call, AuditReport.call_id == Call.id)

            if batch_id:
                base = base.where(Call.batch_id == batch_id)
            if verdict:
                base = base.where(AuditReport.verdict == verdict)
            if severity:
                base = base.where(AuditReport.max_severity == severity)
            if category:
                base = base.where(
                    AuditReport.violations.any(Violation.category == category)
                )
            if search:
                pattern = f"%{search.strip()}%"
                base = base.where(
                    or_(
                        Call.external_call_id.ilike(pattern),
                        Call.audio_filename.ilike(pattern),
                        Call.raw_transcript.ilike(pattern),
                        AuditReport.summary.ilike(pattern),
                    )
                )

            count_stmt = select(func.count()).select_from(base.subquery())
            total = int(session.execute(count_stmt).scalar_one())

            items_stmt = (
                base.options(
                    joinedload(AuditReport.call),
                    selectinload(AuditReport.violations),
                )
                .order_by(AuditReport.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            items = list(session.execute(items_stmt).unique().scalars().all())
            return items, total

    def record_duplicate_attempt(
        self,
        existing_call_id: str,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Append an immutable DUPLICATE_REJECTED event to an existing call."""

        def _insert_event(session: Session) -> AuditEvent:
            event = AuditEvent(
                id=new_uuid(),
                call_id=existing_call_id,
                event_type=AuditEventType.DUPLICATE_REJECTED.value,
                details_json={"reason": reason, **(details or {})},
            )
            session.add(event)
            session.flush()
            return event

        return self.db.writer.execute_with_retry(_insert_event)

    def save_audit_or_get_duplicate(
        self,
        call_data: dict[str, Any],
        report_data: dict[str, Any],
        violations_data: list[dict[str, Any]],
        events_data: list[dict[str, Any]] | None = None,
    ) -> tuple[Call, bool]:
        """Atomically persist Call + AuditReport + Violations + Events.

        Returns (Call, is_duplicate). If a concurrent write inserts the same
        content_hash or external_call_id first, catches IntegrityError and
        returns the existing Call with is_duplicate=True.
        """
        content_hash = call_data["content_hash"]
        external_call_id = call_data.get("external_call_id")

        def _tx(session: Session) -> tuple[Call, bool]:
            existing = self._find_duplicate_in_session(
                session, content_hash, external_call_id
            )
            if existing is not None:
                return existing, True

            call_id = call_data.get("id") or new_uuid()
            report_id = report_data.get("id") or new_uuid()

            call_obj = Call(id=call_id, **{k: v for k, v in call_data.items() if k != "id"})
            report_obj = AuditReport(
                id=report_id,
                call_id=call_id,
                **{k: v for k, v in report_data.items() if k not in {"id", "call_id"}},
            )
            session.add(call_obj)
            session.add(report_obj)

            for v_data in violations_data:
                v_obj = Violation(
                    id=v_data.get("id") or new_uuid(),
                    audit_report_id=report_id,
                    **{k: v for k, v in v_data.items() if k not in {"id", "audit_report_id"}},
                )
                session.add(v_obj)

            for e_data in events_data or []:
                e_obj = AuditEvent(
                    id=e_data.get("id") or new_uuid(),
                    call_id=call_id,
                    **{k: v for k, v in e_data.items() if k not in {"id", "call_id"}},
                )
                session.add(e_obj)

            session.flush()
            loaded = self._find_duplicate_in_session(session, content_hash, external_call_id)
            assert loaded is not None
            return loaded, False

        try:
            return self.db.writer.execute_with_retry(_tx)
        except IntegrityError:
            existing = self.find_duplicate_call(content_hash, external_call_id)
            if existing is None:
                raise
            return existing, True

    def bulk_save_audits(
        self,
        records: Iterable[dict[str, Any]],
        batch_size: int = 1000,
    ) -> dict[str, int]:
        """Persist large audit batches safely through ControlledSQLiteWriter.

        Each record item is a dict with keys:
          - call: dict
          - report: dict
          - violations: list[dict]
          - events: list[dict] (optional)
        """
        stats = {
            "inserted": 0,
            "duplicates_skipped": 0,
            "violations_inserted": 0,
            "fail_safe_count": 0,
        }

        def _insert_chunk(session: Session, chunk: list[dict[str, Any]]) -> int:
            hashes = [item["call"]["content_hash"] for item in chunk]
            ext_ids = [
                item["call"]["external_call_id"]
                for item in chunk
                if item["call"].get("external_call_id")
            ]

            existing_hashes = set(
                session.scalars(
                    select(Call.content_hash).where(Call.content_hash.in_(hashes))
                ).all()
            )
            existing_ext_ids: set[str] = set()
            if ext_ids:
                existing_ext_ids = set(
                    session.scalars(
                        select(Call.external_call_id).where(
                            Call.external_call_id.in_(ext_ids)
                        )
                    ).all()
                )

            calls_to_add: list[Call] = []
            reports_to_add: list[AuditReport] = []
            violations_to_add: list[Violation] = []
            events_to_add: list[AuditEvent] = []

            seen_hashes = set(existing_hashes)
            seen_ext_ids = set(existing_ext_ids)

            for item in chunk:
                c_data = item["call"]
                c_hash = c_data["content_hash"]
                ext_id = c_data.get("external_call_id")

                if c_hash in seen_hashes or (ext_id and ext_id in seen_ext_ids):
                    stats["duplicates_skipped"] += 1
                    continue

                seen_hashes.add(c_hash)
                if ext_id:
                    seen_ext_ids.add(ext_id)

                call_id = c_data.get("id") or new_uuid()
                r_data = item["report"]
                report_id = r_data.get("id") or new_uuid()

                calls_to_add.append(
                    Call(id=call_id, **{k: v for k, v in c_data.items() if k != "id"})
                )
                reports_to_add.append(
                    AuditReport(
                        id=report_id,
                        call_id=call_id,
                        **{k: v for k, v in r_data.items() if k not in {"id", "call_id"}},
                    )
                )

                if r_data.get("verdict") == Verdict.FAIL_SAFE_REVIEW.value:
                    stats["fail_safe_count"] += 1

                for v_data in item.get("violations", []):
                    violations_to_add.append(
                        Violation(
                            id=v_data.get("id") or new_uuid(),
                            audit_report_id=report_id,
                            **{
                                k: v
                                for k, v in v_data.items()
                                if k not in {"id", "audit_report_id"}
                            },
                        )
                    )

                for e_data in item.get("events", []):
                    events_to_add.append(
                        AuditEvent(
                            id=e_data.get("id") or new_uuid(),
                            call_id=call_id,
                            **{
                                k: v
                                for k, v in e_data.items()
                                if k not in {"id", "call_id"}
                            },
                        )
                    )

            if calls_to_add:
                session.add_all(calls_to_add)
                session.add_all(reports_to_add)
                if violations_to_add:
                    session.add_all(violations_to_add)
                if events_to_add:
                    session.add_all(events_to_add)

            stats["inserted"] += len(calls_to_add)
            stats["violations_inserted"] += len(violations_to_add)
            return len(calls_to_add)

        self.db.writer.write_in_batches(records, _insert_chunk, batch_size=batch_size)
        return stats

    def get_summary_metrics(self) -> dict[str, Any]:
        """Compute aggregate KPIs across all persisted audit reports and violations."""
        with self.db.read_session() as session:
            total_calls = int(session.scalar(select(func.count(Call.id))) or 0)
            total_reports = int(session.scalar(select(func.count(AuditReport.id))) or 0)

            verdict_rows = session.execute(
                select(AuditReport.verdict, func.count(AuditReport.id)).group_by(
                    AuditReport.verdict
                )
            ).all()
            verdict_counts = {row[0]: int(row[1]) for row in verdict_rows}

            severity_rows = session.execute(
                select(AuditReport.max_severity, func.count(AuditReport.id)).group_by(
                    AuditReport.max_severity
                )
            ).all()
            severity_counts = {row[0]: int(row[1]) for row in severity_rows}

            category_rows = session.execute(
                select(Violation.category, func.count(Violation.id)).group_by(
                    Violation.category
                )
            ).all()
            category_counts = {row[0]: int(row[1]) for row in category_rows}

            total_violations = int(session.scalar(select(func.count(Violation.id))) or 0)
            avg_latency_ms = float(
                session.scalar(select(func.avg(AuditReport.processing_time_ms))) or 0.0
            )
            duplicate_events = int(
                session.scalar(
                    select(func.count(AuditEvent.id)).where(
                        AuditEvent.event_type == AuditEventType.DUPLICATE_REJECTED.value
                    )
                )
                or 0
            )

            return {
                "total_calls": total_calls,
                "total_reports": total_reports,
                "total_violations": total_violations,
                "verdict_counts": verdict_counts,
                "severity_counts": severity_counts,
                "category_counts": category_counts,
                "avg_processing_time_ms": round(avg_latency_ms, 3),
                "duplicate_attempts_blocked": duplicate_events,
            }

    def create_batch_job(self, job_type: str, total_records: int) -> BatchJob:
        """Create a new BatchJob row in QUEUED status."""

        def _create(session: Session) -> BatchJob:
            job = BatchJob(
                id=new_uuid(),
                job_type=job_type,
                total_records=total_records,
                status=BatchStatus.QUEUED.value,
            )
            session.add(job)
            session.flush()
            return job

        return self.db.writer.execute_with_retry(_create)

    def update_batch_job(self, job_id: str, **fields: Any) -> BatchJob | None:
        """Update progress or completion status of a BatchJob."""

        def _update(session: Session) -> BatchJob | None:
            job = session.get(BatchJob, job_id)
            if job is None:
                return None
            for key, value in fields.items():
                setattr(job, key, value)
            if fields.get("status") in {
                BatchStatus.COMPLETED.value,
                BatchStatus.FAILED.value,
            } and "completed_at" not in fields:
                job.completed_at = utc_now()
            session.flush()
            return job

        return self.db.writer.execute_with_retry(_update)

    def get_batch_job(self, job_id: str) -> BatchJob | None:
        """Return a BatchJob by ID."""
        with self.db.read_session() as session:
            return session.get(BatchJob, job_id)

    def list_batch_jobs(self, limit: int = 20) -> list[BatchJob]:
        """List recent BatchJobs ordered newest first."""
        with self.db.read_session() as session:
            stmt = select(BatchJob).order_by(BatchJob.started_at.desc()).limit(limit)
            return list(session.scalars(stmt).all())
