"""FastAPI dependency providers pulling initialized singletons from app.state."""

from __future__ import annotations

from fastapi import Request

from backend.app.config import Settings
from backend.app.db.repositories import AuditRepository
from backend.app.db.session import DatabaseManager
from backend.app.detection.policy_loader import PolicyRegistry
from backend.app.services.audit_service import AuditService
from backend.app.services.batch_service import BatchService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db_manager(request: Request) -> DatabaseManager:
    return request.app.state.db_manager


def get_repo(request: Request) -> AuditRepository:
    return request.app.state.repo


def get_registry(request: Request) -> PolicyRegistry:
    return request.app.state.registry


def get_audit_service(request: Request) -> AuditService:
    return request.app.state.audit_service


def get_batch_service(request: Request) -> BatchService:
    return request.app.state.batch_service
