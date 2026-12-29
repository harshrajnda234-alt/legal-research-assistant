"""Schema upgrades for databases created on Day 1/2.

``schema.sql`` defines the current shape for a fresh database.  SQLite's
``CREATE TABLE IF NOT EXISTS`` does not add columns, so this module upgrades an
existing database in place.  It is idempotent and preserves corpus rows.
"""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = "5"

NEW_PINS_TABLE = """
CREATE TABLE pinned_sections (
    id                  INTEGER PRIMARY KEY,
    thread_id           INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    user_id             INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    section_id          INTEGER REFERENCES sections(id) ON DELETE SET NULL,
    document_short_name TEXT NOT NULL,
    section_number      TEXT NOT NULL,
    note                TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (thread_id, document_short_name, section_number)
)
"""


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(row["name"])
        for row in connection.execute(f"PRAGMA table_info({table})")
    }


def _add_column(
    connection: sqlite3.Connection, table: str, name: str, definition: str
) -> None:
    if name not in _columns(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def _migrate_users(connection: sqlite3.Connection) -> None:
    """Rename the legacy ``email`` column to ``username`` and normalise it."""
    columns = _columns(connection, "users")
    if "username" not in columns and "email" in columns:
        connection.execute("ALTER TABLE users RENAME COLUMN email TO username")
    connection.execute("UPDATE users SET username = trim(username)")
    try:
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_nocase "
            "ON users(username COLLATE NOCASE)"
        )
    except sqlite3.IntegrityError as error:
        raise RuntimeError(
            "cannot add the case-insensitive username index because two users "
            "differ only by letter case; rename one with the app.users CLI"
        ) from error


def _migrate_pins(connection: sqlite3.Connection) -> None:
    """Rebuild the Day 1 user-wide pin table as per-thread pins."""
    if "thread_id" in _columns(connection, "pinned_sections"):
        return

    connection.execute("ALTER TABLE pinned_sections RENAME TO pinned_sections_legacy")
    connection.execute(NEW_PINS_TABLE)

    rows = connection.execute(
        """
        SELECT ps.user_id, ps.section_id, s.number, d.short_name
        FROM pinned_sections_legacy ps
        JOIN sections s ON s.id = ps.section_id
        JOIN documents d ON d.id = s.document_id
        JOIN users u ON u.id = ps.user_id
        ORDER BY ps.id
        """
    ).fetchall()

    threads_by_user: dict[int, int] = {}
    for row in rows:
        user_id = int(row["user_id"])
        if user_id not in threads_by_user:
            cursor = connection.execute(
                """
                INSERT INTO threads (user_id, title, reference, notes)
                VALUES (?, 'Imported pins', NULL, '')
                """,
                (user_id,),
            )
            threads_by_user[user_id] = int(cursor.lastrowid)
        connection.execute(
            """
            INSERT OR IGNORE INTO pinned_sections
                (thread_id, user_id, section_id, document_short_name,
                 section_number, note)
            VALUES (?, ?, ?, ?, ?, NULL)
            """,
            (
                threads_by_user[user_id],
                user_id,
                int(row["section_id"]),
                str(row["short_name"]),
                str(row["number"]),
            ),
        )

    connection.execute("DROP TABLE pinned_sections_legacy")


def migrate(connection: sqlite3.Connection) -> None:
    """Apply every upgrade needed by the current schema."""
    _add_column(connection, "threads", "reference", "TEXT")
    _add_column(connection, "threads", "notes", "TEXT NOT NULL DEFAULT ''")
    _add_column(
        connection,
        "thread_messages",
        "answer_id",
        "INTEGER REFERENCES answers(id) ON DELETE SET NULL",
    )
    _migrate_users(connection)
    _migrate_pins(connection)

    _add_column(
        connection,
        "usage_log",
        "answer_id",
        "INTEGER REFERENCES answers(id) ON DELETE SET NULL",
    )
    _add_column(connection, "usage_log", "question_length", "INTEGER")
    _add_column(connection, "usage_log", "supported", "INTEGER")
    _add_column(connection, "usage_log", "refusal_code", "TEXT")
    _add_column(connection, "usage_log", "refusal_reason", "TEXT")
    _add_column(connection, "answers", "refusal_code", "TEXT")
    _add_column(connection, "usage_log", "latency_ms", "INTEGER")
    _add_column(connection, "usage_log", "model", "TEXT")

    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_pins_thread "
        "ON pinned_sections(thread_id, created_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_answer "
        "ON thread_messages(answer_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_answers_thread "
        "ON answers(thread_id, created_at)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS brain_clauses (
            id          INTEGER PRIMARY KEY,
            section_id  INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
            ordinal     INTEGER NOT NULL,
            clause_text TEXT NOT NULL,
            embedding   BLOB NOT NULL,
            model_name  TEXT NOT NULL,
            UNIQUE (section_id, ordinal)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS brain_cache (
            id              INTEGER PRIMARY KEY,
            question_norm   TEXT NOT NULL,
            question_raw    TEXT NOT NULL,
            embedding       BLOB NOT NULL,
            answer          TEXT NOT NULL,
            citations_json  TEXT NOT NULL,
            corpus_sig      TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            hit_count       INTEGER NOT NULL DEFAULT 1,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE (question_norm, corpus_sig, embedding_model)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_brain_clauses_section "
        "ON brain_clauses(section_id, ordinal)"
    )
    connection.execute(
        "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (SCHEMA_VERSION,),
    )
    connection.commit()
