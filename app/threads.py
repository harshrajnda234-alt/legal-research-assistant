"""Research threads, saved answers and pinned provisions.

Every function that touches a thread takes ``user_id`` and filters on it, so a
route can never read or change another user's matter.  Pins resolve first by
the stored section id and then by the stable (document short name, section
number) key, which survives a re-ingest that replaces section rows.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from app.answer import REFUSAL_MESSAGE
from app.db import db_lock
from app.library import citation_label

LABEL_SPLIT = re.compile(r"\s+[sr]\.\s+", re.IGNORECASE)


def list_threads(
    connection: sqlite3.Connection, user_id: int
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT t.id, t.title, t.reference, t.created_at, t.updated_at,
               (SELECT count(*) FROM answers a
                WHERE a.thread_id = t.id) AS answer_count,
               (SELECT count(*) FROM pinned_sections p
                WHERE p.thread_id = t.id) AS pin_count
        FROM threads t
        WHERE t.user_id = ?
        ORDER BY t.updated_at DESC, t.id DESC
        """,
        (user_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_thread(
    connection: sqlite3.Connection, thread_id: int, user_id: int
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT id, user_id, title, reference, notes, created_at, updated_at
        FROM threads WHERE id = ? AND user_id = ?
        """,
        (thread_id, user_id),
    ).fetchone()
    return None if row is None else dict(row)


def create_thread(
    connection: sqlite3.Connection,
    user_id: int,
    title: str,
    reference: str | None = None,
) -> int:
    title = title.strip()
    if not title:
        raise ValueError("a thread needs a title")
    reference = (reference or "").strip() or None
    with db_lock(connection):
        cursor = connection.execute(
            "INSERT INTO threads (user_id, title, reference) VALUES (?, ?, ?)",
            (user_id, title, reference),
        )
        connection.commit()
        return int(cursor.lastrowid)


def rename_thread(
    connection: sqlite3.Connection,
    thread_id: int,
    user_id: int,
    title: str,
    reference: str | None = None,
) -> bool:
    title = title.strip()
    if not title:
        raise ValueError("a thread needs a title")
    with db_lock(connection):
        cursor = connection.execute(
            """
            UPDATE threads
            SET title = ?, reference = ?, updated_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            (title, (reference or "").strip() or None, thread_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def delete_thread(
    connection: sqlite3.Connection, thread_id: int, user_id: int
) -> bool:
    with db_lock(connection):
        cursor = connection.execute(
            "DELETE FROM threads WHERE id = ? AND user_id = ?", (thread_id, user_id)
        )
        connection.commit()
        return cursor.rowcount > 0


def update_notes(
    connection: sqlite3.Connection, thread_id: int, user_id: int, notes: str
) -> bool:
    with db_lock(connection):
        cursor = connection.execute(
            """
            UPDATE threads SET notes = ?, updated_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            (notes, thread_id, user_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def save_answer_to_thread(
    connection: sqlite3.Connection,
    answer_id: int,
    thread_id: int,
    user_id: int,
) -> bool:
    """Attach a stored answer to an owned thread and snapshot its messages."""
    with db_lock(connection):
        if get_thread(connection, thread_id, user_id) is None:
            return False
        answer = connection.execute(
            """
            SELECT id, question, answer, supported, thread_id
            FROM answers WHERE id = ? AND user_id = ?
            """,
            (answer_id, user_id),
        ).fetchone()
        if answer is None:
            return False
        if answer["thread_id"] is not None:
            return int(answer["thread_id"]) == thread_id

        content = str(answer["answer"] or REFUSAL_MESSAGE)
        connection.execute(
            "INSERT INTO thread_messages (thread_id, role, content) VALUES (?, 'user', ?)",
            (thread_id, str(answer["question"])),
        )
        connection.execute(
            """
            INSERT INTO thread_messages (thread_id, role, content, answer_id)
            VALUES (?, 'assistant', ?, ?)
            """,
            (thread_id, content, answer_id),
        )
        connection.execute(
            "UPDATE answers SET thread_id = ?, user_id = ? WHERE id = ?",
            (thread_id, user_id, answer_id),
        )
        connection.execute(
            "UPDATE threads SET updated_at = datetime('now') WHERE id = ?",
            (thread_id,),
        )
        connection.commit()
        return True


def _section_row(
    connection: sqlite3.Connection, section_id: int | None
) -> dict[str, Any] | None:
    if section_id is None:
        return None
    row = connection.execute(
        """
        SELECT s.id, s.number, s.heading, s.body, s.parent, s.kind,
               d.slug AS document_slug, d.title AS document_title,
               d.short_name, d.doc_type, d.year
        FROM sections s JOIN documents d ON d.id = s.document_id
        WHERE s.id = ?
        """,
        (section_id,),
    ).fetchone()
    return None if row is None else dict(row)


def section_by_key(
    connection: sqlite3.Connection,
    short_name: str,
    number: str,
    document_slug: str | None = None,
) -> dict[str, Any] | None:
    """Resolve a stored citation/pin without relying on its old row id."""
    if document_slug:
        row = connection.execute(
            """
            SELECT s.id, s.number, s.heading, s.body, s.parent, s.kind,
                   d.slug AS document_slug, d.title AS document_title,
                   d.short_name, d.doc_type, d.year
            FROM sections s JOIN documents d ON d.id = s.document_id
            WHERE d.slug = ? AND s.number = ?
            """,
            (document_slug, number),
        ).fetchone()
        if row is not None:
            return dict(row)
    row = connection.execute(
        """
        SELECT s.id, s.number, s.heading, s.body, s.parent, s.kind,
               d.slug AS document_slug, d.title AS document_title,
               d.short_name, d.doc_type, d.year
        FROM sections s JOIN documents d ON d.id = s.document_id
        WHERE d.short_name = ? AND s.number = ?
        """,
        (short_name, number),
    ).fetchone()
    return None if row is None else dict(row)


def _short_name_from_label(label: str) -> str:
    return LABEL_SPLIT.split(label, maxsplit=1)[0].strip()


def _label_for(short_name: str, number: str) -> str:
    if "schedule" in number.lower():
        return f"{short_name}, {number}"
    prefix = "s." if not short_name.endswith("Rules") else "r."
    return f"{short_name} {prefix} {number}"


def resolve_citation(
    connection: sqlite3.Connection, citation: dict[str, Any]
) -> dict[str, Any]:
    number = str(citation.get("number", ""))
    short_name = str(citation.get("short_name", "")) or _short_name_from_label(
        str(citation.get("label", ""))
    )
    section = _section_row(connection, citation.get("section_id"))
    if section is None:
        section = section_by_key(
            connection,
            short_name,
            number,
            citation.get("document") or None,
        )
    return {
        "label": citation_label(section)
        if section is not None
        else str(citation.get("label") or _label_for(short_name, number)),
        "number": number,
        "heading": str(citation.get("heading", "")),
        "section": section,
        "missing": section is None,
    }


def thread_messages(
    connection: sqlite3.Connection, thread_id: int
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT m.id, m.role, m.content, m.answer_id, m.created_at,
               a.question, a.answer, a.supported, a.refusal_reason,
               a.citations_json, a.latency_ms, a.model
        FROM thread_messages m
        LEFT JOIN answers a ON a.id = m.answer_id
        WHERE m.thread_id = ?
        ORDER BY m.id
        """,
        (thread_id,),
    ).fetchall()
    messages: list[dict[str, Any]] = []
    for row in rows:
        message = dict(row)
        message["supported"] = (
            None if message["supported"] is None else bool(message["supported"])
        )
        citations: list[dict[str, Any]] = []
        if message["citations_json"]:
            try:
                stored = json.loads(str(message["citations_json"]))
            except json.JSONDecodeError:
                stored = []
            if isinstance(stored, list):
                citations = [
                    resolve_citation(connection, item)
                    for item in stored
                    if isinstance(item, dict)
                ]
        message["citations"] = citations
        messages.append(message)
    return messages


def pin_section(
    connection: sqlite3.Connection,
    thread_id: int,
    user_id: int,
    section_id: int,
    note: str | None = None,
) -> int | None:
    with db_lock(connection):
        if get_thread(connection, thread_id, user_id) is None:
            return None
        section = _section_row(connection, section_id)
        if section is None:
            return None
        connection.execute(
            """
            INSERT INTO pinned_sections
                (thread_id, user_id, section_id, document_short_name,
                 section_number, note)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id, document_short_name, section_number)
            DO UPDATE SET section_id = excluded.section_id, note = excluded.note
            """,
            (
                thread_id,
                user_id,
                section_id,
                section["short_name"],
                section["number"],
                (note or "").strip() or None,
            ),
        )
        connection.execute(
            "UPDATE threads SET updated_at = datetime('now') WHERE id = ?",
            (thread_id,),
        )
        connection.commit()
        row = connection.execute(
            """
            SELECT id FROM pinned_sections
            WHERE thread_id = ? AND document_short_name = ? AND section_number = ?
            """,
            (thread_id, section["short_name"], section["number"]),
        ).fetchone()
        return None if row is None else int(row["id"])


def unpin_section(
    connection: sqlite3.Connection, thread_id: int, user_id: int, pin_id: int
) -> bool:
    with db_lock(connection):
        if get_thread(connection, thread_id, user_id) is None:
            return False
        cursor = connection.execute(
            """
            DELETE FROM pinned_sections
            WHERE id = ? AND thread_id = ? AND user_id = ?
            """,
            (pin_id, thread_id, user_id),
        )
        connection.execute(
            "UPDATE threads SET updated_at = datetime('now') WHERE id = ?",
            (thread_id,),
        )
        connection.commit()
        return cursor.rowcount > 0


def list_pins(
    connection: sqlite3.Connection, thread_id: int
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT id, section_id, document_short_name, section_number, note,
               created_at
        FROM pinned_sections WHERE thread_id = ?
        ORDER BY created_at, id
        """,
        (thread_id,),
    ).fetchall()
    pins: list[dict[str, Any]] = []
    for row in rows:
        pin = dict(row)
        section = _section_row(connection, pin["section_id"])
        if section is None:
            section = section_by_key(
                connection, pin["document_short_name"], pin["section_number"]
            )
        pin["section"] = section
        pin["missing"] = section is None
        pin["label"] = (
            citation_label(section)
            if section is not None
            else _label_for(pin["document_short_name"], pin["section_number"])
        )
        pins.append(pin)
    return pins


def pinned_keys(
    connection: sqlite3.Connection, thread_id: int
) -> set[tuple[str, str]]:
    return {
        (str(row["document_short_name"]), str(row["section_number"]))
        for row in connection.execute(
            """
            SELECT document_short_name, section_number
            FROM pinned_sections WHERE thread_id = ?
            """,
            (thread_id,),
        )
    }
