"""Policy inspection endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_registry
from backend.app.db.models import ViolationCategory
from backend.app.detection.policy_loader import PolicyRegistry
from backend.app.schemas.policy import PolicyListResponse, PolicySummaryResponse

router = APIRouter(prefix="/api/v1/policies", tags=["Policies"])


@router.get("", response_model=PolicyListResponse, summary="List active safety & invariant policies")
async def list_policies(
    category: ViolationCategory | None = Query(default=None),
    registry: PolicyRegistry = Depends(get_registry),
) -> PolicyListResponse:
    """Return active YAML policy definitions."""
    items = registry.by_category(category) if category else registry.all_policies
    summaries = [
        PolicySummaryResponse(
            id=p.id,
            name=p.name,
            category=p.category,
            description=p.description,
            severity=p.severity,
            detector_type=p.detector_type,
            speaker_scope=p.speaker_scope,
            remediation=p.detection_criteria.remediation,
        )
        for p in items
    ]
    return PolicyListResponse(
        total=len(summaries),
        categories=registry.categories(),
        policies=summaries,
    )
