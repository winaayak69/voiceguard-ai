"""Database engine creation, SQLite WAL configuration, and controlled writer."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.config import Settings, get_settings
from backend.app.db.models import Base

T = TypeVar("T")


def _is_sqlite(database_url: str) -> bool:
    return database_url.startswith("sqlite")


def _is_sqlite_memory(database_url: str) -> bool:
    return _is_sqlite(database_url) and (
        ":memory:" in database_url or "mode=memory" in database_url
    )


def create_db_engine(settings: Settings | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite WAL concurrency."""
    cfg = settings or get_settings()
    database_url = cfg.database_url

    engine_kwargs: dict[str, Any] = {
        "echo": cfg.debug,
        "future": True,
        "pool_pre_ping": True,
    }

    if _is_sqlite(database_url):
        timeout_sec = max(cfg.sqlite_busy_timeout_ms / 1000.0, 1.0)
        engine_kwargs["connect_args"] = {
            "check_same_thread": False,
            "timeout": timeout_sec,
        }
        if _is_sqlite_memory(database_url):
            engine_kwargs["poolclass"] = StaticPool
        else:
            db_file = Path(database_url.removeprefix("sqlite:///"))
            if db_file.parent:
                db_file.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(database_url, **engine_kwargs)

    if _is_sqlite(database_url):
        is_memory = _is_sqlite_memory(database_url)
        busy_timeout_ms = cfg.sqlite_busy_timeout_ms

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
                if not is_memory:
                    cursor.execute("PRAGMA journal_mode=WAL;")
                    cursor.execute("PRAGMA synchronous=NORMAL;")
                    cursor.execute("PRAGMA temp_store=MEMORY;")
                    cursor.execute("PRAGMA cache_size=-64000;")
            finally:
                cursor.close()

    return engine


class ControlledSQLiteWriter:
    """Serializes write transactions and executes chunked batch inserts safely.

    SQLite WAL supports high-concurrency reads alongside a single active writer.
    Routing writes through this controller prevents write-lock contention storms
    under concurrent API traffic and 100k bulk ingestion.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        max_retries: int = 5,
        base_backoff_sec: float = 0.02,
    ) -> None:
        self._session_factory = session_factory
        self._write_lock = threading.RLock()
        self._max_retries = max_retries
        self._base_backoff_sec = base_backoff_sec

    @contextmanager
    def write_session(self) -> Generator[Session, None, None]:
        """Acquire the write lock and manage a single atomic transaction."""
        with self._write_lock:
            session = self._session_factory()
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

    def execute_with_retry(self, fn: Callable[[Session], T]) -> T:
        """Execute a write callback under the write lock, retrying transient SQLITE_BUSY."""
        attempt = 0
        while True:
            try:
                with self.write_session() as session:
                    return fn(session)
            except OperationalError as exc:
                msg = str(exc).lower()
                is_locked = "locked" in msg or "busy" in msg
                if not is_locked or attempt >= self._max_retries:
                    raise
                time.sleep(self._base_backoff_sec * (2**attempt))
                attempt += 1

    def write_in_batches(
        self,
        items: Iterable[T],
        batch_fn: Callable[[Session, list[T]], int],
        batch_size: int = 1000,
    ) -> int:
        """Commit records in bounded chunks to keep WAL frames and memory predictable."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        total_written = 0
        chunk: list[T] = []

        for item in items:
            chunk.append(item)
            if len(chunk) >= batch_size:
                current_chunk = chunk
                chunk = []
                total_written += self.execute_with_retry(
                    lambda session, c=current_chunk: batch_fn(session, c)
                )

        if chunk:
            total_written += self.execute_with_retry(
                lambda session, c=chunk: batch_fn(session, c)
            )

        return total_written


class DatabaseManager:
    """Holds the SQLAlchemy engine, sessionmaker, and controlled writer."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = create_db_engine(self.settings)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        self.writer = ControlledSQLiteWriter(self.session_factory)

    def init_db(self) -> None:
        """Create schema tables, apply lightweight column migrations, and verify connectivity."""
        Base.metadata.create_all(bind=self.engine)
        with self.engine.begin() as conn:
            conn.execute(text("SELECT 1"))
            if _is_sqlite(self.settings.database_url):
                cols = {
                    row[1]
                    for row in conn.execute(text("PRAGMA table_info(calls);")).all()
                }
                if "batch_id" not in cols:
                    conn.execute(
                        text("ALTER TABLE calls ADD COLUMN batch_id VARCHAR(36)")
                    )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_calls_batch_id ON calls (batch_id)"
                    )
                )

    @contextmanager
    def read_session(self) -> Generator[Session, None, None]:
        """Open a short-lived read-only session (concurrent under WAL)."""
        session = self.session_factory()
        try:
            yield session
        finally:
            session.close()

    def dispose(self) -> None:
        """Dispose engine connections cleanly."""
        self.engine.dispose()
