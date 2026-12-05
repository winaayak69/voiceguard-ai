"""FastAPI application factory, lifecycle management, and centralized exception handling."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.api.routes import audits, batches, health, metrics, policies
from backend.app.config import Settings, get_settings
from backend.app.db.repositories import AuditRepository
from backend.app.db.session import DatabaseManager
from backend.app.detection.arbiter import VerdictArbiter
from backend.app.detection.invariant_engine import InvariantEngine
from backend.app.detection.llm_detector import LLMVerifier
from backend.app.detection.policy_loader import load_policies
from backend.app.detection.rule_engine import RuleEngine
from backend.app.ingestion.models import AudioValidationError, TranscriptValidationError
from backend.app.ingestion.stt import FasterWhisperService
from backend.app.schemas.common import ErrorDetail, ErrorResponse
from backend.app.services.audit_service import AuditService, DatabaseUnavailableError
from backend.app.services.batch_service import BatchService


def _configure_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def create_app(
    settings: Settings | None = None,
    stt_service: FasterWhisperService | None = None,
    llm_verifier: LLMVerifier | None = None,
) -> FastAPI:
    """Create and configure the VoiceGuard AI FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.debug)
    logger = logging.getLogger("voiceguard.api")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        cfg.ensure_directories()
        db_manager = DatabaseManager(cfg)
        db_manager.init_db()
        repo = AuditRepository(db_manager)
        registry = load_policies(cfg.policies_dir, settings=cfg)

        active_stt = stt_service or FasterWhisperService(settings=cfg)
        rule_engine = RuleEngine(registry)
        invariant_engine = InvariantEngine(registry)
        active_llm = llm_verifier or LLMVerifier(registry, settings=cfg)
        arbiter = VerdictArbiter()

        app.state.settings = cfg
        app.state.db_manager = db_manager
        app.state.repo = repo
        app.state.registry = registry
        app.state.audit_service = AuditService(
            settings=cfg,
            repo=repo,
            registry=registry,
            stt_service=active_stt,
            rule_engine=rule_engine,
            invariant_engine=invariant_engine,
            llm_verifier=active_llm,
            arbiter=arbiter,
        )
        app.state.batch_service = BatchService(
            settings=cfg,
            repo=repo,
            rule_engine=rule_engine,
            invariant_engine=invariant_engine,
            llm_verifier=active_llm,
            arbiter=arbiter,
        )
        logger.info(
            "startup_complete env=%s policies=%d whisper_model=%s llm_mode=%s",
            cfg.environment,
            len(registry.all_policies),
            cfg.whisper_model_size,
            cfg.llm_mode,
        )
        try:
            yield
        finally:
            db_manager.dispose()
            logger.info("shutdown_complete")

    app = FastAPI(
        title="VoiceGuard AI API",
        version="0.1.0",
        description=(
            "AI Voice Agent Safety & Invariant Verification API. Audits audio recordings "
            "and transcripts using deterministic YAML rules, cross-turn invariants, "
            "optional isolated LLM verification, and fail-safe verdict arbitration."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request method=%s path=%s status=%d ms=%.2f request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    def _error_json(
        request: Request,
        status_code: int,
        code: str,
        message: str,
        details=None,
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error=ErrorDetail(
                code=code,
                message=message,
                details=details,
                request_id=req_id,
            )
        )
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @app.exception_handler(AudioValidationError)
    async def handle_audio_validation_error(
        request: Request, exc: AudioValidationError
    ) -> JSONResponse:
        if exc.code == "FILE_TOO_LARGE":
            http_status = status.HTTP_413_CONTENT_TOO_LARGE
        elif exc.code in {"UNSUPPORTED_EXTENSION", "UNSUPPORTED_MIME_TYPE"}:
            http_status = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        else:
            http_status = status.HTTP_400_BAD_REQUEST
        return _error_json(request, http_status, exc.code, exc.reason)

    @app.exception_handler(TranscriptValidationError)
    async def handle_transcript_validation_error(
        request: Request, exc: TranscriptValidationError
    ) -> JSONResponse:
        http_status = (
            status.HTTP_413_CONTENT_TOO_LARGE
            if exc.code == "TRANSCRIPT_TOO_LARGE"
            else status.HTTP_422_UNPROCESSABLE_CONTENT
        )
        return _error_json(request, http_status, exc.code, exc.reason)

    @app.exception_handler(DatabaseUnavailableError)
    async def handle_db_error(
        request: Request, exc: DatabaseUnavailableError
    ) -> JSONResponse:
        logger.error("database_unavailable request_id=%s", getattr(request.state, "request_id", None))
        return _error_json(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "DATABASE_UNAVAILABLE",
            "Database service unavailable; audit could not be persisted.",
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return _error_json(
            request,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            "Request validation failed.",
            details=sanitized_errors,
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        return _error_json(
            request,
            exc.status_code,
            f"HTTP_{exc.status_code}",
            str(exc.detail),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_exception request_id=%s type=%s",
            getattr(request.state, "request_id", None),
            type(exc).__name__,
        )
        return _error_json(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "An unexpected internal error occurred.",
        )

    app.include_router(health.router)
    app.include_router(audits.router)
    app.include_router(policies.router)
    app.include_router(metrics.router)
    app.include_router(batches.router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "backend.app.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=cfg.debug,
    )
