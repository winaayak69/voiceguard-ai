"""Shared pytest fixtures for VoiceGuard AI."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from backend.app.config import Settings
from backend.app.db.repositories import AuditRepository
from backend.app.db.session import DatabaseManager


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings backed by a temporary file SQLite database."""
    db_path = tmp_path / "test_voiceguard.db"
    upload_dir = tmp_path / "uploads"
    policies_dir = tmp_path / "policies"
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        upload_dir=upload_dir,
        policies_dir=policies_dir,
        sqlite_busy_timeout_ms=5000,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture
def db_manager(temp_settings: Settings) -> Generator[DatabaseManager, None, None]:
    """Initialize and yield a clean DatabaseManager for each test."""
    manager = DatabaseManager(temp_settings)
    manager.init_db()
    try:
        yield manager
    finally:
        manager.dispose()


@pytest.fixture
def repo(db_manager: DatabaseManager) -> AuditRepository:
    """Return an AuditRepository bound to the test DatabaseManager."""
    return AuditRepository(db_manager)
