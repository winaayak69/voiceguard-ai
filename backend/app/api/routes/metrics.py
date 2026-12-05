"""Aggregate audit metrics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from backend.app.api.dependencies import get_repo
from backend.app.db.repositories import AuditRepository
from backend.app.schemas.audit import SummaryMetricsResponse

router = APIRouter(prefix="/api/v1/metrics", tags=["Metrics"])


@router.get("", response_model=SummaryMetricsResponse, summary="Get aggregate audit metrics")
async def get_metrics(
    repo: AuditRepository = Depends(get_repo),
) -> SummaryMetricsResponse:
    """Return overall call, verdict, severity, category, and deduplication counts."""
    data = await run_in_threadpool(repo.get_summary_metrics)
    return SummaryMetricsResponse(**data)
