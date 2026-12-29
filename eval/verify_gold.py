"""Verify the Day 3 gold set before any evaluation run.

Checks, and fails loudly (exit 1) on any violation:

* exactly 40 questions: 30 in-scope and 10 out-of-scope;
* unique question ids and unique question text;
* every in-scope question has at least one expected section;
* every expected (document slug, section number) exists in the library;
* every out-of-scope question has an empty expected list.

The helper :func:`validate_gold` is separated from database loading so it can
be unit tested without the full library.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.settings import load_settings  # noqa: E402

GOLD_PATH = ROOT / "eval/gold_questions.yaml"
TOTAL_QUESTIONS = 40
IN_SCOPE_QUESTIONS = 30
OUT_OF_SCOPE_QUESTIONS = 10
SCOPES = {"in-scope", "out-of-scope"}


def load_questions(path: Path = GOLD_PATH) -> list[dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise ValueError(f"{path} must contain a 'questions' list")
    questions = raw["questions"]
    if not all(isinstance(question, dict) for question in questions):
        raise ValueError(f"{path}: every question must be a mapping")
    return questions


def validate_gold(
    questions: Iterable[dict[str, Any]],
    existing: set[tuple[str, str]],
) -> list[str]:
    """Return every problem in the gold set; an empty list means valid."""
    questions = list(questions)
    errors: list[str] = []
    if len(questions) != TOTAL_QUESTIONS:
        errors.append(
            f"expected {TOTAL_QUESTIONS} questions, found {len(questions)}"
        )

    ids: set[str] = set()
    texts: set[str] = set()
    in_scope = 0
    out_of_scope = 0

    for index, question in enumerate(questions, start=1):
        label = f"question #{index}"
        question_id = question.get("id")
        text = question.get("question")
        scope = question.get("scope")
        expected_sections = question.get("expected_sections")

        if not isinstance(question_id, str) or not question_id.strip():
            errors.append(f"{label}: missing id")
            question_id = label
        else:
            label = question_id
            if question_id in ids:
                errors.append(f"{label}: duplicate id")
            ids.add(question_id)

        if not isinstance(text, str) or not text.strip():
            errors.append(f"{label}: missing question text")
        elif text in texts:
            errors.append(f"{label}: duplicate question text")
        else:
            texts.add(text)

        if scope not in SCOPES:
            errors.append(f"{label}: scope must be one of {sorted(SCOPES)}")
            continue
        if not isinstance(expected_sections, list):
            errors.append(f"{label}: expected_sections must be a list")
            continue

        if scope == "in-scope":
            in_scope += 1
            if not expected_sections:
                errors.append(f"{label}: in-scope question has no expected sections")
            seen: set[tuple[str, str]] = set()
            for expected in expected_sections:
                doc = expected.get("doc") if isinstance(expected, dict) else None
                section = (
                    expected.get("section") if isinstance(expected, dict) else None
                )
                if not isinstance(doc, str) or not doc.strip():
                    errors.append(f"{label}: expected entry missing doc")
                    continue
                if section is None or str(section).strip() == "":
                    errors.append(f"{label}: expected entry missing section")
                    continue
                key = (doc, str(section))
                if key in seen:
                    errors.append(f"{label}: duplicate expected section {key}")
                seen.add(key)
                if key not in existing:
                    errors.append(
                        f"{label}: doc={doc} section={section} is not in the "
                        "ingested library"
                    )
        else:
            out_of_scope += 1
            if expected_sections:
                errors.append(
                    f"{label}: out-of-scope question must have empty "
                    "expected_sections"
                )

    if in_scope != IN_SCOPE_QUESTIONS:
        errors.append(
            f"expected {IN_SCOPE_QUESTIONS} in-scope questions, found {in_scope}"
        )
    if out_of_scope != OUT_OF_SCOPE_QUESTIONS:
        errors.append(
            f"expected {OUT_OF_SCOPE_QUESTIONS} out-of-scope questions, "
            f"found {out_of_scope}"
        )
    return errors


def existing_sections(database: Path) -> set[tuple[str, str]]:
    if not database.exists():
        raise FileNotFoundError(
            f"library database not found at {database}; run python -m app.ingest"
        )
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT d.slug, s.number
            FROM sections s
            JOIN documents d ON d.id = s.document_id
            """
        ).fetchall()
    return {(str(row["slug"]), str(row["number"])) for row in rows}


def main() -> int:
    settings = load_settings()
    try:
        questions = load_questions()
        existing = existing_sections(Path(settings.database))
    except (FileNotFoundError, ValueError, yaml.YAMLError) as error:
        print(f"FAIL: {error}")
        return 1

    errors = validate_gold(questions, existing)
    print(f"{len(questions)} gold questions loaded")
    print(f"  existing sections: {len(existing)}")
    in_scope = sum(1 for question in questions if question.get("scope") == "in-scope")
    out_of_scope = sum(
        1 for question in questions if question.get("scope") == "out-of-scope"
    )
    print(f"  in-scope:     {in_scope}")
    print(f"  out-of-scope: {out_of_scope}")

    if errors:
        print("\nGOLD SET ERRORS (fail loudly):")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("Gold set is valid: counts, uniqueness, scopes and sections all check out.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
