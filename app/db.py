"""SQLite connection and schema helpers."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.sql"


class ThreadSafeCursor:
    """Proxy cursor that serializes row fetches against the connection lock."""

    def __init__(self, cursor: sqlite3.Cursor, lock: threading.RLock) -> None:
        self._cursor = cursor
        self._lock = lock

    def fetchone(self) -> Any:
        with self._lock:
            return self._cursor.fetchone()

    def fetchmany(self, size: int = 1) -> list[Any]:
        with self._lock:
            return self._cursor.fetchmany(size)

    def fetchall(self) -> list[Any]:
        with self._lock:
            return self._cursor.fetchall()

    def __iter__(self) -> Iterator[Any]:
        return iter(self.fetchall())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class ThreadSafeConnection(sqlite3.Connection):
    """SQLite connection serialized with an RLock for FastAPI worker threads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def execute(self, sql: str, parameters: Any = (), /) -> ThreadSafeCursor:  # type: ignore[override]
        with self._lock:
            return ThreadSafeCursor(super().execute(sql, parameters), self._lock)

    def executemany(self, sql: str, seq_of_parameters: Any, /) -> ThreadSafeCursor:  # type: ignore[override]
        with self._lock:
            return ThreadSafeCursor(
                super().executemany(sql, seq_of_parameters), self._lock
            )

    def executescript(self, sql_script: str, /) -> ThreadSafeCursor:  # type: ignore[override]
        with self._lock:
            return ThreadSafeCursor(super().executescript(sql_script), self._lock)

    def commit(self) -> None:
        with self._lock:
            super().commit()

    def rollback(self) -> None:
        with self._lock:
            super().rollback()

    def close(self) -> None:
        with self._lock:
            super().close()


def connect(database: Path) -> sqlite3.Connection:
    """Open a connection with the pragmas the application relies on."""
    database.parent.mkdir(parents=True, exist_ok=True)
    # The web app uses one connection from FastAPI's worker thread pool;
    # ThreadSafeConnection serializes operations under an RLock.
    connection = sqlite3.connect(
        database,
        factory=ThreadSafeConnection,
        check_same_thread=False,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def init_db(database: Path) -> sqlite3.Connection:
    """Create or upgrade the schema.  Safe to call repeatedly."""
    connection = connect(database)
    connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    from app.migrate import migrate

    migrate(connection)
    return connection


def db_lock(connection: Any) -> Any:
    """Return the connection's RLock when available, else a no-op context."""
    return getattr(connection, "lock", nullcontext())


def get_meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
