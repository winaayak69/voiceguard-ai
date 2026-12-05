"""Health and readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from backend.app.api.dependencies import get_db_manager, get_registry, get_settings_dep
from backend.app.config import Settings
from backend.app.db.session import DatabaseManager
from backend.app.detection.policy_loader import PolicyRegistry
from backend.app.schemas.common import HealthResponse

router = APIRouter(tags=["Health"])


def _check_db(db: DatabaseManager) -> bool:
    try:
        with db.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@router.get("/health", response_model=HealthResponse, summary="Service healthcheck")
async def healthcheck(
    response: Response,
    settings: Settings = Depends(get_settings_dep),
    db: DatabaseManager = Depends(get_db_manager),
    registry: PolicyRegistry = Depends(get_registry),
) -> HealthResponse:
    """Verify database connectivity and loaded policy/Whisper configuration."""
    db_ok = await run_in_threadpool(_check_db, db)
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.environment,
        database_connected=db_ok,
        policies_loaded=len(registry.all_policies),
        whisper_model_size=settings.whisper_model_size,
        whisper_device=settings.whisper_device,
        whisper_compute_type=settings.whisper_compute_type,
        llm_mode=settings.llm_mode,
        llm_provider=settings.llm_provider,
    )
