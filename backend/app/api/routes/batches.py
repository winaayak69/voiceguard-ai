"""Batch audit orchestration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from starlette.concurrency import run_in_threadpool

from backend.app.api.dependencies import get_batch_service, get_repo
from backend.app.db.models import Verdict
from backend.app.db.repositories import AuditRepository
from backend.app.schemas.batch import BatchJobResponse, BatchResultsResponse, BatchSubmitRequest
from backend.app.services.audit_service import report_to_history_item
from backend.app.services.batch_service import BatchService, batch_job_to_response

router = APIRouter(prefix="/api/v1/batches", tags=["Batches"])


@router.post(
    "",
    response_model=BatchJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a batch of calls/transcripts for bounded processing",
)
async def create_batch(
    payload: BatchSubmitRequest,
    background_tasks: BackgroundTasks,
    batch_service: BatchService = Depends(get_batch_service),
) -> BatchJobResponse:
    """Create a batch job and process records in bounded chunks off the event loop."""
    job = await run_in_threadpool(
        batch_service.create_job,
        payload.job_type,
        len(payload.records),
    )
    background_tasks.add_task(
        batch_service.process_batch_records,
        job.id,
        payload.records,
    )
    return batch_job_to_response(job)


@router.get(
    "/{batch_id}",
    response_model=BatchJobResponse,
    summary="Get batch job status and progress",
)
async def get_batch_status(
    batch_id: str,
    repo: AuditRepository = Depends(get_repo),
) -> BatchJobResponse:
    """Retrieve status and throughput metrics for a batch job."""
    job = await run_in_threadpool(repo.get_batch_job, batch_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch job '{batch_id}' not found.",
        )
    return batch_job_to_response(job)


@router.get(
    "/{batch_id}/results",
    response_model=BatchResultsResponse,
    summary="Retrieve paginated audit results for a batch job",
)
async def get_batch_results(
    batch_id: str,
    verdict: Verdict | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repo: AuditRepository = Depends(get_repo),
) -> BatchResultsResponse:
    """Fetch paginated audit outcomes produced by a specific batch job."""
    job = await run_in_threadpool(repo.get_batch_job, batch_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch job '{batch_id}' not found.",
        )

    reports, total = await run_in_threadpool(
        repo.list_reports,
        verdict.value if verdict else None,
        None,
        None,
        None,
        batch_id,
        limit,
        offset,
    )
    return BatchResultsResponse(
        job=batch_job_to_response(job),
        items=[report_to_history_item(r) for r in reports],
        total=total,
        limit=limit,
        offset=offset,
    )
