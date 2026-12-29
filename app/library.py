"""Library browsing: document trees, section lookup and safe FTS search."""

from __future__ import annotations

import html
import re
import sqlite3
from typing import Any, Mapping

from markupsafe import Markup

from app.retrieval import fts_query

SEARCH_MODES = ("text", "lookup")
SUBSECTION_SUFFIX = re.compile(r"\s*\(\d+[A-Za-z]?\)\s*$")
NUMBER_PREFIX = re.compile(r"^(?:s(?:ection)?|r(?:ule)?)\.?\s*", re.IGNORECASE)
SNIPPET_MARK = ("[[H]]", "[[/H]]")


def citation_label(section: Mapping[str, Any]) -> str:
    """Canonical label such as ``IT Act s. 66C`` or ``DPDP Rules r. 7``."""
    if section["kind"] == "schedule":
        return f"{section['short_name']}, {section['number']}"
    prefix = "s." if section["doc_type"] == "act" else "r."
    return f"{section['short_name']} {prefix} {section['number']}"


def normalize_number(value: str) -> str:
    """Normalise a user-entered number, resolving a subsection to its parent."""
    value = SUBSECTION_SUFFIX.sub("", value.strip())
    value = NUMBER_PREFIX.sub("", value)
    return re.sub(r"\s+", "", value).upper()


def list_documents(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT d.id, d.slug, d.title, d.short_name, d.doc_type, d.year,
               d.source_url, d.source_note,
               (SELECT count(*) FROM sections s
                WHERE s.document_id = d.id AND s.kind = 'section') AS section_count,
               (SELECT count(*) FROM sections s
                WHERE s.document_id = d.id AND s.kind = 'schedule') AS schedule_count
        FROM documents d ORDER BY d.id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def get_document(
    connection: sqlite3.Connection, slug: str
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT d.id, d.slug, d.title, d.short_name, d.doc_type, d.year,
               d.source_url, d.source_note,
               (SELECT count(*) FROM sections s
                WHERE s.document_id = d.id AND s.kind = 'section') AS section_count,
               (SELECT count(*) FROM sections s
                WHERE s.document_id = d.id AND s.kind = 'schedule') AS schedule_count
        FROM documents d WHERE d.slug = ?
        """,
        (slug,),
    ).fetchone()
    return None if row is None else dict(row)


def document_tree(
    connection: sqlite3.Connection, document_id: int
) -> list[dict[str, Any]]:
    """Return contiguous chapter/schedule groups in source order."""
    rows = connection.execute(
        """
        SELECT id, number, heading, parent, kind
        FROM sections WHERE document_id = ?
        ORDER BY ordinal, id
        """,
        (document_id,),
    ).fetchall()

    groups: list[dict[str, Any]] = []
    for row in rows:
        section = dict(row)
        if section["kind"] == "schedule":
            name = "Schedules"
        elif section["parent"]:
            name = str(section["parent"])
        else:
            name = "Provisions"
        if not groups or groups[-1]["name"] != name:
            groups.append({"name": name, "entries": []})
        groups[-1]["entries"].append(section)
    return groups


def resolve_section(
    connection: sqlite3.Connection, document_id: int, number: str
) -> dict[str, Any] | None:
    """Find a section by number, with ``8(6)`` resolving to section 8."""
    target = normalize_number(number)
    if not target:
        return None
    rows = connection.execute(
        """
        SELECT id, number, heading, kind
        FROM sections WHERE document_id = ?
        """,
        (document_id,),
    ).fetchall()
    for row in rows:
        if normalize_number(str(row["number"])) == target:
            return dict(row)
    return None


def render_snippet(raw: str) -> Markup:
    escaped = html.escape(raw)
    escaped = escaped.replace(SNIPPET_MARK[0], "<mark>").replace(
        SNIPPET_MARK[1], "</mark>"
    )
    return Markup(escaped)


def _mark_text(text: str, needle: str) -> Markup:
    escaped = html.escape(text)
    if not needle:
        return Markup(escaped)
    pattern = re.compile(re.escape(html.escape(needle)), re.IGNORECASE)
    return Markup(pattern.sub(lambda match: f"<mark>{match.group(0)}</mark>", escaped))


def _result(row: Mapping[str, Any], snippet: Markup) -> dict[str, Any]:
    result = dict(row)
    result["snippet"] = snippet
    result["label"] = citation_label(result)
    return result


def search_sections(
    connection: sqlite3.Connection,
    query: str,
    mode: str,
    document_slug: str | None = None,
) -> list[dict[str, Any]]:
    """Search without the LLM.  ``mode`` is ``text`` (FTS5) or ``lookup``."""
    query = query.strip()
    if not query:
        return []
    mode = mode if mode in SEARCH_MODES else "text"
    if mode == "text":
        return _search_text(connection, query, document_slug)
    return _search_lookup(connection, query, document_slug)


def _search_text(
    connection: sqlite3.Connection, query: str, document_slug: str | None
) -> list[dict[str, Any]]:
    match_query = fts_query(query)
    if not match_query:
        return []
    sql = """
        SELECT s.id, s.number, s.heading, s.body, s.kind, s.parent,
               d.slug AS document_slug, d.title AS document_title,
               d.short_name, d.doc_type,
               snippet(sections_fts, -1, ?, ?, '…', 24) AS raw_snippet
        FROM sections_fts
        JOIN sections s ON s.id = sections_fts.rowid
        JOIN documents d ON d.id = s.document_id
        WHERE sections_fts MATCH ?
    """
    parameters: list[Any] = [SNIPPET_MARK[0], SNIPPET_MARK[1], match_query]
    if document_slug:
        sql += " AND d.slug = ?"
        parameters.append(document_slug)
    sql += " ORDER BY bm25(sections_fts, 3.0, 1.0), d.id, s.ordinal LIMIT 50"
    rows = connection.execute(sql, parameters).fetchall()
    results = [
        _result(row, render_snippet(str(row["raw_snippet"] or "")))
        for row in rows
    ]
    # Also surface exact section-number matches (e.g. "66C" or "43A") when
    # searching in default text mode, since sections_fts indexes heading/body only.
    target = normalize_number(query)
    if target and len(query.split()) <= 3 and re.match(r"^\d{1,3}[A-Z]{0,2}$", target):
        seen_ids = {int(item["id"]) for item in results}
        num_sql = """
            SELECT s.id, s.number, s.heading, s.body, s.kind, s.parent,
                   d.slug AS document_slug, d.title AS document_title,
                   d.short_name, d.doc_type
            FROM sections s
            JOIN documents d ON d.id = s.document_id
            WHERE upper(replace(s.number, ' ', '')) = ?
        """
        num_params: list[Any] = [target]
        if document_slug:
            num_sql += " AND d.slug = ?"
            num_params.append(document_slug)
        num_sql += " ORDER BY d.id, s.ordinal"
        extra: list[dict[str, Any]] = []
        for row in connection.execute(num_sql, num_params).fetchall():
            if int(row["id"]) in seen_ids:
                continue
            snippet_text = _mark_text(
                str(row["heading"] or row["body"][:140] or row["number"]),
                query.strip(),
            )
            extra.append(_result(row, snippet_text))
        if extra:
            results = extra + results
    return results[:50]


def _search_lookup(
    connection: sqlite3.Connection, query: str, document_slug: str | None
) -> list[dict[str, Any]]:
    target = normalize_number(query)
    like = f"%{query.strip()}%"
    sql = """
        SELECT s.id, s.number, s.heading, s.body, s.kind, s.parent,
               d.slug AS document_slug, d.title AS document_title,
               d.short_name, d.doc_type
        FROM sections s
        JOIN documents d ON d.id = s.document_id
        WHERE (
            upper(replace(s.number, ' ', '')) = ?
            OR s.number LIKE ?
            OR s.heading LIKE ?
        )
    """
    parameters: list[Any] = [target, f"%{query.strip()}%", like]
    if document_slug:
        sql += " AND d.slug = ?"
        parameters.append(document_slug)
    sql += """
        ORDER BY CASE WHEN upper(replace(s.number, ' ', '')) = ? THEN 0 ELSE 1 END,
                 d.id, s.ordinal
        LIMIT 50
    """
    parameters.append(target)
    rows = connection.execute(sql, parameters).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        number_match = normalize_number(str(row["number"])) == target
        snippet_text = _mark_text(
            str(row["heading"] or row["number"]), query.strip()
        ) if not number_match else _mark_text(str(row["heading"] or ""), query.strip())
        results.append(_result(row, snippet_text))
    return results
