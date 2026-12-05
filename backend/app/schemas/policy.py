"""Pydantic schemas for policy inspection endpoints."""

from __future__ import annotations

from pydantic import BaseModel

from backend.app.db.models import Severity, ViolationCategory


class PolicySummaryResponse(BaseModel):
    """Read-only summary of a loaded YAML policy."""

    id: str
    name: str
    category: ViolationCategory
    description: str
    severity: Severity
    detector_type: str
    speaker_scope: str
    remediation: str


class PolicyListResponse(BaseModel):
    """List of active policies and categories."""

    total: int
    categories: list[ViolationCategory]
    policies: list[PolicySummaryResponse]
