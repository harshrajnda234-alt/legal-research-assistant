#!/usr/bin/env python3
"""Create a clean preloaded database for the release artifact.

Copies the corpus tables (documents, sections, chunks, FTS index) from a built
database and removes every row that belongs to a user: accounts, answers,
threads, pins, usage events and evaluation runs.  The result can be shipped in
``dist/<app>-1.0.0.zip`` without leaking a reviewer's questions or password
hashes.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

USER_TABLES = (
    "brain_cache",
    "thread_messages",
    "pinned_sections",
    "threads",
    "answers",
    "usage_log",
    "eval_runs",
    "users",
)
CORPUS_TABLES = ("documents", "sections", "chunks", "sections_fts", "meta")


def counts(connection: sqlite3.Connection) -> dict[str, int]:
    result: dict[str, int] = {}
    for table in CORPUS_TABLES:
        try:
            result[table] = int(
                connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            )
        except sqlite3.Error:
            result[table] = -1
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=str(ROOT / "data" / "library.db"),
        help="built database to copy",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "build" / "data" / "library.db"),
        help="clean database to write",
    )
    args = parser.parse_args(argv)

    source = Path(args.source)
    output = Path(args.output)
    if not source.is_file():
        print(
            f"source database not found at {source}; run "
            ".venv/bin/python -m app.ingest first",
            file=sys.stderr,
        )
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    src = sqlite3.connect(source)
    dst = sqlite3.connect(output)
    try:
        src.backup(dst)
        dst.execute("PRAGMA foreign_keys = OFF")
        for table in USER_TABLES:
            try:
                dst.execute(f"DELETE FROM {table}")
            except sqlite3.Error as error:
                print(f"warning: could not clear {table}: {error}", file=sys.stderr)
        dst.execute("PRAGMA foreign_keys = ON")
        dst.commit()
        dst.execute("VACUUM")
        dst.commit()
        result = counts(dst)
        if result["sections"] <= 0 or result["chunks"] <= 0:
            print(
                "clean database has no sections/chunks; refusing to ship it",
                file=sys.stderr,
            )
            return 1
    finally:
        src.close()
        dst.close()
    print(
        f"clean release database: {output} "
        f"({result['documents']} documents, {result['sections']} sections, "
        f"{result['chunks']} chunks; user tables cleared)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
