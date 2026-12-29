"""Build the searchable corpus from the registered PDFs.

Run with ``python -m app.ingest``.  Re-running is safe: sections are matched
on (document, number), unchanged sections keep their row IDs and embeddings,
and sections deleted from a source PDF are removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Iterable

import numpy as np
import yaml

from app.db import connect, get_meta, init_db, set_meta
from app.parser import ParsedSection, ParseResult, parse_pdf
from app.settings import AppSettings, load_settings

SUBSECTION_START = re.compile(r"(?=\(\d+[A-Za-z]?\)\s)")
SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\[])")


@dataclass(frozen=True)
class DocumentSpec:
    slug: str
    title: str
    short_name: str
    doc_type: str
    year: int
    pdf: Path
    page_start: int
    page_end: int
    source_url: str | None
    source_note: str | None


@dataclass
class ChunkRow:
    section_id: int
    ordinal: int
    text: str
    token_count: int
    embedding_text: str


def load_registry(settings: AppSettings) -> list[DocumentSpec]:
    raw = yaml.safe_load(settings.registry.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("documents"), list):
        raise ValueError(f"{settings.registry}: expected a 'documents' list")

    specs: list[DocumentSpec] = []
    for index, entry in enumerate(raw["documents"], start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"{settings.registry}: document #{index} is not a mapping")
        try:
            pages = entry["pages"]
            if not isinstance(pages, list) or len(pages) != 2:
                raise ValueError("'pages' must be [start, end]")
            spec = DocumentSpec(
                slug=str(entry["slug"]),
                title=str(entry["title"]),
                short_name=str(entry["short_name"]),
                doc_type=str(entry["type"]),
                year=int(entry["year"]),
                pdf=(settings.project_root / str(entry["pdf"])).resolve(),
                page_start=int(pages[0]),
                page_end=int(pages[1]),
                source_url=entry.get("source_url"),
                source_note=entry.get("source_note"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{settings.registry}: document #{index}: {error}") from error
        if spec.doc_type not in {"act", "rules"}:
            raise ValueError(f"{settings.registry}: {spec.slug}: type must be act or rules")
        if not spec.pdf.is_file():
            raise FileNotFoundError(
                f"{settings.registry}: {spec.slug}: PDF not found at {spec.pdf}"
            )
        specs.append(spec)

    slugs = [spec.slug for spec in specs]
    if len(slugs) != len(set(slugs)):
        raise ValueError(f"{settings.registry}: duplicate document slug")
    if not specs:
        raise ValueError(f"{settings.registry}: no documents registered")
    return specs


def estimate_tokens(text: str, chars_per_token: int) -> int:
    return max(1, math.ceil(len(text) / chars_per_token))


def _split_long_text(text: str, max_chars: int, chars_per_token: int) -> list[str]:
    """Split an oversized paragraph at sentence, then word, boundaries."""
    pieces: list[str] = []
    for sentence in SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            pieces.append(sentence)
            continue
        words = sentence.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and len(candidate) > max_chars:
                pieces.append(current)
                current = word
            else:
                current = candidate
        if current:
            pieces.append(current)
    return pieces


def chunk_body(body: str, max_tokens: int, chars_per_token: int) -> list[str]:
    """Pack a section into ~max_tokens chunks without breaking subsections."""
    max_chars = max_tokens * chars_per_token
    pieces: list[str] = []
    for part in SUBSECTION_START.split(body):
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_chars:
            pieces.append(part)
        else:
            pieces.extend(_split_long_text(part, max_chars, chars_per_token))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)

    if not chunks and body.strip():
        chunks = [body.strip()]
    return chunks


def content_hash(section: ParsedSection) -> str:
    payload = "\x1f".join(
        [
            section.number,
            section.heading,
            section.body,
            section.parent or "",
            str(section.ordinal),
            section.kind,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embedding_text(doc: DocumentSpec, section: ParsedSection, chunk: str) -> str:
    label = f"{doc.short_name} {section.number}"
    if section.heading:
        label += f": {section.heading}"
    return f"{label}\n{chunk}"


def _report(spec: DocumentSpec, result: ParseResult) -> dict:
    flat = {
        "slug": spec.slug,
        "title": spec.title,
        "pdf": str(spec.pdf),
        "pages": [spec.page_start, spec.page_end],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    flat.update(result.report())
    flat["sections"] = [
        {
            "number": section.number,
            "kind": section.kind,
            "heading": section.heading,
            "parent": section.parent,
            "body_chars": len(section.body),
        }
        for section in result.sections
    ]
    return flat


def _upsert_document(connection, spec: DocumentSpec, project_root: Path) -> int:
    try:
        pdf_path = spec.pdf.relative_to(project_root).as_posix()
    except ValueError:
        pdf_path = str(spec.pdf)

    connection.execute(
        """
        INSERT INTO documents
            (slug, title, short_name, doc_type, year, source_url, source_note,
             pdf_path, page_start, page_end)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(slug) DO UPDATE SET
            title = excluded.title,
            short_name = excluded.short_name,
            doc_type = excluded.doc_type,
            year = excluded.year,
            source_url = excluded.source_url,
            source_note = excluded.source_note,
            pdf_path = excluded.pdf_path,
            page_start = excluded.page_start,
            page_end = excluded.page_end
        """,
        (
            spec.slug,
            spec.title,
            spec.short_name,
            spec.doc_type,
            spec.year,
            spec.source_url,
            spec.source_note,
            pdf_path,
            spec.page_start,
            spec.page_end,
        ),
    )
    row = connection.execute("SELECT id FROM documents WHERE slug = ?", (spec.slug,)).fetchone()
    assert row is not None
    return int(row["id"])


def run_ingest(settings: AppSettings) -> dict[str, int]:
    specs = load_registry(settings)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    connection = init_db(settings.database)
    model_name = settings.embeddings.model
    reembed_all = get_meta(connection, "embedding_model") not in (None, model_name)

    parsed_documents: list[tuple[DocumentSpec, ParseResult]] = []
    for spec in specs:
        result = parse_pdf(spec.pdf, spec.page_start, spec.page_end)
        report_path = settings.reports_dir / f"{spec.slug}.json"
        report_path.write_text(
            json.dumps(_report(spec, result), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        parsed_documents.append((spec, result))
        print(
            f"{spec.slug}: {result.section_count} sections, "
            f"{result.schedule_count} schedules, "
            f"{len(result.suspicious_gaps)} gaps, {len(result.warnings)} warnings "
            f"-> {report_path}"
        )

    pending_chunks: list[ChunkRow] = []
    section_total = 0
    inserted_sections = 0
    updated_sections = 0
    removed_sections = 0
    changed_section_ids: set[int] = set()

    try:
        connection.execute("BEGIN")
        for spec, result in parsed_documents:
            document_id = _upsert_document(connection, spec, settings.project_root)
            existing = {
                str(row["number"]): row
                for row in connection.execute(
                    "SELECT id, number, content_hash FROM sections WHERE document_id = ?",
                    (document_id,),
                )
            }
            seen: set[str] = set()
            for section in result.sections:
                seen.add(section.number)
                digest = content_hash(section)
                current = existing.get(section.number)
                if current is None:
                    cursor = connection.execute(
                        """
                        INSERT INTO sections
                            (document_id, number, heading, body, parent, ordinal,
                             kind, content_hash)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            document_id,
                            section.number,
                            section.heading,
                            section.body,
                            section.parent,
                            section.ordinal,
                            section.kind,
                            digest,
                        ),
                    )
                    changed_section_ids.add(int(cursor.lastrowid))
                    inserted_sections += 1
                elif current["content_hash"] != digest or reembed_all:
                    connection.execute(
                        """
                        UPDATE sections
                        SET heading = ?, body = ?, parent = ?, ordinal = ?,
                            kind = ?, content_hash = ?, updated_at = datetime('now')
                        WHERE id = ?
                        """,
                        (
                            section.heading,
                            section.body,
                            section.parent,
                            section.ordinal,
                            section.kind,
                            digest,
                            int(current["id"]),
                        ),
                    )
                    changed_section_ids.add(int(current["id"]))
                    if current["content_hash"] != digest or reembed_all:
                        updated_sections += 1
                section_total += 1

            for number, row in existing.items():
                if number not in seen:
                    connection.execute("DELETE FROM sections WHERE id = ?", (int(row["id"]),))
                    removed_sections += 1

            # Pull IDs after upsert so new and existing sections are treated alike.
            id_by_number = {
                str(row["number"]): int(row["id"])
                for row in connection.execute(
                    "SELECT id, number FROM sections WHERE document_id = ?", (document_id,)
                )
            }
            for section in result.sections:
                section_id = id_by_number[section.number]
                if section_id not in changed_section_ids:
                    continue
                chunks = chunk_body(
                    section.body,
                    settings.embeddings.chunk_tokens,
                    settings.embeddings.chars_per_token,
                )
                for ordinal, text in enumerate(chunks):
                    pending_chunks.append(
                        ChunkRow(
                            section_id=section_id,
                            ordinal=ordinal,
                            text=text,
                            token_count=estimate_tokens(
                                text, settings.embeddings.chars_per_token
                            ),
                            embedding_text=embedding_text(spec, section, text),
                        )
                    )

        if changed_section_ids:
            section_ids = sorted(changed_section_ids)
            marks = ",".join("?" for _ in section_ids)
            connection.execute(
                f"DELETE FROM chunks WHERE section_id IN ({marks})", section_ids
            )

        if pending_chunks:
            from app.retrieval import load_embedding_model

            print(
                f"embedding {len(pending_chunks)} chunks with {model_name} "
                f"({len(changed_section_ids)} changed sections)"
            )
            model = load_embedding_model(model_name)
            vectors = model.encode(
                [row.embedding_text for row in pending_chunks],
                batch_size=settings.embeddings.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            for row, vector in zip(pending_chunks, vectors):
                connection.execute(
                    """
                    INSERT INTO chunks (section_id, ordinal, text, token_count, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        row.section_id,
                        row.ordinal,
                        row.text,
                        row.token_count,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    ),
                )
        set_meta(connection, "embedding_model", model_name)
        connection.execute("INSERT INTO sections_fts(sections_fts) VALUES ('rebuild')")
        connection.commit()
    except Exception:
        connection.rollback()
        raise

    totals = {
        "documents": len(specs),
        "sections": section_total,
        "inserted": inserted_sections,
        "updated": updated_sections,
        "removed": removed_sections,
        "chunks": len(pending_chunks),
    }
    connection.close()
    return totals


def main(argv: Iterable[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    settings_path = Path("settings.yaml")
    if args:
        if len(args) == 2 and args[0] == "--settings":
            settings_path = Path(args[1])
        else:
            print("usage: python -m app.ingest [--settings PATH]", file=sys.stderr)
            return 2
    settings = load_settings(settings_path)
    totals = run_ingest(settings)
    print(
        f"done: {totals['documents']} documents, {totals['sections']} sections "
        f"({totals['inserted']} new, {totals['updated']} updated, "
        f"{totals['removed']} removed), {totals['chunks']} chunks embedded"
    )
    print(f"database: {settings.database}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
