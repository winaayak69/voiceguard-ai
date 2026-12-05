"""CLI and helper entrypoint to initialize the VoiceGuard AI SQLite database."""

from __future__ import annotations

from backend.app.config import Settings, get_settings
from backend.app.db.session import DatabaseManager


def initialize_database(settings: Settings | None = None) -> DatabaseManager:
    """Ensure local directories exist, initialize tables, and enable SQLite WAL."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    manager = DatabaseManager(cfg)
    manager.init_db()
    return manager


if __name__ == "__main__":
    db = initialize_database()
    print(f"Database initialized at {db.settings.database_url}")
    db.dispose()
