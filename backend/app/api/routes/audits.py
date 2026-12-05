"""Single-call audit endpoints for audio uploads, transcripts, and history."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from starlette.concurrency import run_in_threadpool

from backend.app.api.dependencies import get_audit_service, get_repo, get_settings_dep
from backend.app.config import Settings
from backend.app.db.models import Severity, Verdict, ViolationCategory
from backend.app.db.repositories import AuditRepository
from backend.app.ingestion.models import AudioValidationError
from backend.app.schemas.audit import (
    AuditHistoryResponse,
    AuditReportResponse,
    StructuredAuditRequest,
    TranscriptAuditRequest,
    ViolationsListResponse,
)
from backend.app.services.audit_service import AuditService, report_to_history_item

router = APIRouter(prefix="/api/v1/audits", tags=["Audits"])


@router.post(
    "/audio",
    response_model=AuditReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and audit an audio recording",
)
async def audit_audio(
    response: Response,
    file: UploadFile = File(...),
    external_call_id: str | None = Form(default=None, max_length=128),
    language: str | None = Form(default=None, max_length=16),
    settings: Settings = Depends(get_settings_dep),
    audit_service: AuditService = Depends(get_audit_service),
) -> AuditReportResponse:
    """Validate an uploaded audio recording, transcribe via Faster-Whisper, and audit."""
    max_bytes = settings.max_audio_size_bytes
    chunks: list[bytes] = []
    total_read = 0
    while chunk := await file.read(65536):
        total_read += len(chunk)
        if total_read > max_bytes:
            raise AudioValidationError(
                f"Audio file size exceeds limit of {settings.max_audio_size_mb} MB.",
                code="FILE_TOO_LARGE",
            )
        chunks.append(chunk)

    payload = b"".join(chunks)
    result = await run_in_threadpool(
        audit_service.audit_audio_bytes,
        payload,
        file.filename,
        file.content_type,
        external_call_id,
        language,
    )
    if result.is_duplicate:
        response.status_code = status.HTTP_200_OK
    return result


@router.post(
    "/transcript",
    response_model=AuditReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Audit a raw text or JSON transcript",
)
async def audit_transcript(
    payload: TranscriptAuditRequest,
    response: Response,
    audit_service: AuditService = Depends(get_audit_service),
) -> AuditReportResponse:
    """Ingest, normalize, verify, and persist a raw text transcript."""
    result = await run_in_threadpool(
        audit_service.audit_transcript,
        payload.transcript,
        payload.external_call_id,
        payload.language,
    )
    if result.is_duplicate:
        response.status_code = status.HTTP_200_OK
    return result


@router.post(
    "/structured",
    response_model=AuditReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Audit structured conversation turns",
)
async def audit_structured(
    payload: StructuredAuditRequest,
    response: Response,
    audit_service: AuditService = Depends(get_audit_service),
) -> AuditReportResponse:
    """Ingest, verify, and persist pre-segmented speaker turns."""
    result = await run_in_threadpool(
        audit_service.audit_structured_turns,
        payload.turns,
        payload.external_call_id,
        payload.language,
    )
    if result.is_duplicate:
        response.status_code = status.HTTP_200_OK
    return result


@router.get(
    "/{audit_id}",
    response_model=AuditReportResponse,
    summary="Retrieve an audit report by report_id or call_id",
)
async def get_audit_report(
    audit_id: str,
    audit_service: AuditService = Depends(get_audit_service),
) -> AuditReportResponse:
    """Fetch full audit report, violations, turns, and audit events."""
    result = await run_in_threadpool(audit_service.get_audit, audit_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit '{audit_id}' not found.",
        )
    return result


@router.get(
    "/{audit_id}/violations",
    response_model=ViolationsListResponse,
    summary="Retrieve violations and evidence for an audit report",
)
async def get_audit_violations(
    audit_id: str,
    audit_service: AuditService = Depends(get_audit_service),
) -> ViolationsListResponse:
    """Fetch evidence-backed violations for a specific audit."""
    result = await run_in_threadpool(audit_service.get_audit, audit_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit '{audit_id}' not found.",
        )
    return ViolationsListResponse(
        report_id=result.report_id,
        call_id=result.call_id,
        verdict=result.verdict,
        max_severity=result.max_severity,
        total_violations=len(result.violations),
        violations=result.violations,
    )


@router.get(
    "",
    response_model=AuditHistoryResponse,
    summary="Retrieve paginated audit history with optional filters",
)
async def list_audit_history(
    verdict: Verdict | None = Query(default=None),
    severity: Severity | None = Query(default=None),
    category: ViolationCategory | None = Query(default=None),
    search: str | None = Query(default=None, max_length=128),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repo: AuditRepository = Depends(get_repo),
) -> AuditHistoryResponse:
    """List persisted audit reports ordered newest first."""
    reports, total = await run_in_threadpool(
        repo.list_reports,
        verdict.value if verdict else None,
        severity.value if severity else None,
        category.value if category else None,
        search,
        None,
        limit,
        offset,
    )
    return AuditHistoryResponse(
        items=[report_to_history_item(r) for r in reports],
        total=total,
        limit=limit,
        offset=offset,
    )
