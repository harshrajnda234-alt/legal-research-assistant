#!/usr/bin/env python3
"""Run a 20-question citation audit against the loaded corpus.

For every question the script:
- asks the configured model through the real ``answer_question`` pipeline
  (retrieval, JSON validation, citation resolution and refusal gates);
- re-checks every citation against the SQLite corpus by section id *and* by
  (document slug, section number);
- verifies that the citation has stored body text, i.e. the ``/section/{id}``
  link will render text rather than an empty page;
- writes ``docs/citation_audit.md`` with the question, answer, cited numbers,
  existence/link checks and the first 300 characters of the bare Act text.

A row is flagged when a supported answer has no citations, a cited section is
missing from the corpus, its link target has no text, or its document/number
pair cannot be found independently.  The script exits 1 when any row is
flagged so it can be used as a release gate.

Usage:
    .venv/bin/python scripts/audit_citations.py
    .venv/bin/python scripts/audit_citations.py --settings settings.yaml
    .venv/bin/python scripts/audit_citations.py --ids gq-01,gq-07,gq-31
"""

from __future__ import annotations

import argparse
import html
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answer import answer_question, section_label  # noqa: E402
from app.db import init_db  # noqa: E402
from app.evaluation import check_model, load_gold  # noqa: E402
from app.retrieval import Retriever  # noqa: E402
from app.settings import load_settings  # noqa: E402

DEFAULT_IN_SCOPE = 15
DEFAULT_OUT_SCOPE = 5
EXCERPT_CHARS = 300


def _spread(items: list, count: int) -> list:
    """Pick ``count`` items evenly across the list, preserving order."""
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    step = len(items) / count
    return [items[int(index * step)] for index in range(count)]


def choose_sample(questions: list, ids: list[str] | None = None) -> list:
    """Return the fixed 15 in-scope + 5 out-of-scope audit sample."""
    if ids:
        wanted = {value.strip() for value in ids if value.strip()}
        sample = [question for question in questions if question.id in wanted]
        missing = wanted - {question.id for question in sample}
        if missing:
            raise ValueError("unknown question id(s): " + ", ".join(sorted(missing)))
        return sample
    in_scope = [question for question in questions if question.in_scope]
    out_scope = [question for question in questions if not question.in_scope]
    selected = _spread(in_scope, DEFAULT_IN_SCOPE) + _spread(
        out_scope, DEFAULT_OUT_SCOPE
    )
    order = {question.id: index for index, question in enumerate(questions)}
    return sorted(selected, key=lambda question: order[question.id])


def _cell(value: str) -> str:
    """Escape a value for a Markdown table cell."""
    text = html.escape(value.strip()).replace("|", "&#124;")
    return text.replace("\r\n", "\n").replace("\n", "<br>")


def _excerpt(body: str) -> str:
    text = " ".join(body.split())
    return text[:EXCERPT_CHARS] + ("…" if len(text) > EXCERPT_CHARS else "")


def _section_check(connection, section) -> dict:
    """Check one citation by id and independently by document + number."""
    row = connection.execute(
        """
        SELECT s.id, s.number, s.heading, s.body, s.kind,
               d.slug AS document_slug, d.short_name
        FROM sections s
        JOIN documents d ON d.id = s.document_id
        WHERE s.id = ?
        """,
        (section.id,),
    ).fetchone()
    by_number = connection.execute(
        """
        SELECT s.id, s.body
        FROM sections s
        JOIN documents d ON d.id = s.document_id
        WHERE d.slug = ? AND upper(replace(s.number, ' ', '')) = upper(replace(?, ' ', ''))
        """,
        (section.document_slug, section.number),
    ).fetchone()
    exists = row is not None
    number_exists = by_number is not None
    body = str(row["body"] or "") if row is not None else ""
    link_ok = exists and bool(body.strip())
    return {
        "section_id": section.id,
        "label": section_label(section),
        "number": section.number,
        "document_slug": section.document_slug,
        "exists": exists,
        "number_exists": number_exists,
        "link_ok": link_ok,
        "body": body,
        "heading": str(row["heading"] or "") if row is not None else "",
    }


def _flag_row(
    checks: list[dict], closest_checks: list[dict], supported: bool
) -> list[str]:
    flags: list[str] = []
    if supported and not checks:
        flags.append("supported answer has no citations")
    if not supported and checks:
        flags.append("refusal still carries citations")
    if not supported and not closest_checks:
        flags.append("refusal has no closest provisions")
    for check in checks + closest_checks:
        if not check["exists"]:
            flags.append(f"{check['label']}: section id {check['section_id']} is missing")
        elif not check["number_exists"]:
            flags.append(
                f"{check['label']}: ({check['document_slug']}, {check['number']}) "
                "does not exist in the corpus"
            )
        elif not check["link_ok"]:
            flags.append(f"{check['label']}: /section/{check['section_id']} has no text")
    return flags


def _answer_text(result) -> str:
    if result.supported:
        return result.answer
    reason = result.refusal_reason or result.error or "not supported by the corpus"
    return f"Refused ({result.refusal_code or 'refused'}): {reason}"


def write_report(path: Path, rows: list[dict], settings, total_flags: int) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    try:
        database = settings.database.resolve().relative_to(ROOT)
    except ValueError:
        database = settings.database
    lines = [
        "# Citation audit",
        "",
        f"Generated by `scripts/audit_citations.py` on {stamp}.",
        "",
        "This is a human-verification sheet, not a substitute for reading the",
        "provision. Each row is one real answer from the configured model. A",
        "citation passes only when its section id exists, its",
        "(document, section) pair exists independently, and the stored body",
        "text that `/section/{id}` renders is non-empty. Refusal rows also",
        "check the closest provisions shown to the user; those are orientation",
        "only and are not answers.",
        "",
        f"- Model: `{settings.llm.model}` at `{settings.llm.base_url}`",
        f"- Database: `{database}`",
        f"- Questions audited: {len(rows)}",
        f"- Flagged rows: {total_flags}",
        f"- Result: **{'PASS' if total_flags == 0 else 'FAIL'}**",
        "",
    ]
    if total_flags:
        lines.extend(
            [
                "> **Action required.** The flagged rows below are wrong citation",
                "> paths. Fix the parser or citation-mapping root cause and re-run",
                "> this audit before release.",
                "",
            ]
        )
    lines.extend(
        [
            "| # | Question | Answer | Cited sections | Exists in corpus | Link resolves to text | Bare Act text (first 300 chars) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for index, row in enumerate(rows, start=1):
        checks = row["checks"]
        closest = row["closest"]
        verification = checks or closest
        cited = "<br>".join(_cell(check["label"]) for check in checks)
        if not cited:
            cited = "— (refused; closest checked)" if closest else "— (refused)"
        exists = (
            "<br>".join(
                ("Closest: " if not checks else "")
                + f"{_cell(check['label'])}: "
                + ("yes" if check["exists"] and check["number_exists"] else "NO")
                for check in verification
            )
            or "—"
        )
        links = (
            "<br>".join(
                ("Closest: " if not checks else "")
                + f"/section/{check['section_id']}: "
                + ("yes" if check["link_ok"] else "NO")
                for check in verification
            )
            or "—"
        )
        excerpts = (
            "<br><br>".join(
                ("Closest: " if not checks else "")
                + f"<strong>{_cell(check['label'])}</strong>: "
                + (_cell(_excerpt(check["body"])) or "(empty)")
                for check in verification
            )
            or "—"
        )
        flags = row["flags"]
        marker = " ⚠" if flags else ""
        answer = _cell(row["answer"])
        if flags:
            answer += "<br><br><strong>FLAGS:</strong> " + "<br>".join(
                _cell(flag) for flag in flags
            )
        lines.append(
            f"| {index}{marker} | {_cell(row['question'])} | {answer} | {cited} | "
            f"{exists} | {links} | {excerpts} |"
        )
    lines.extend(
        [
            "",
            "## How to verify by eye",
            "",
            "1. Read the question and answer in the row.",
            "2. Open the bare Act PDF page recorded in `corpus/reports/<slug>.json`,",
            "   or open `/section/{id}` in the running app.",
            "3. Confirm that the 300-character excerpt contains the rule the answer",
            "   describes and that the cited number matches the provision.",
            "4. Confirm the refusal rows name no invented provision and show only",
            "   the closest-sections list.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default="settings.yaml")
    parser.add_argument(
        "--output",
        default=str(ROOT / "docs" / "citation_audit.md"),
        help="Markdown report path",
    )
    parser.add_argument(
        "--ids",
        default="",
        help="comma-separated gold question ids (default: fixed 20-question sample)",
    )
    args = parser.parse_args(argv)

    settings = load_settings(Path(args.settings))
    connection = init_db(settings.database)
    try:
        retriever = Retriever(connection, settings)
        if retriever.chunk_count == 0:
            print("no chunks found; run: python -m app.ingest", file=sys.stderr)
            return 2
        questions = load_gold()
        ids = [value for value in args.ids.split(",") if value.strip()]
        try:
            sample = choose_sample(questions, ids or None)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2

        reachable, message = check_model(settings)
        if not reachable:
            print(f"model unreachable: {message}", file=sys.stderr)
            return 2

        rows: list[dict] = []
        flagged_rows = 0
        started = time.monotonic()
        for index, question in enumerate(sample, start=1):
            print(
                f"[{index}/{len(sample)}] {question.id}: {question.question}",
                flush=True,
            )
            result = answer_question(
                question.question,
                retriever,
                settings,
                connection,
                user_id=None,
            )
            checks = [_section_check(connection, section) for section in result.citations]
            closest_checks = (
                [_section_check(connection, hit.section) for hit in result.closest]
                if not result.supported
                else []
            )
            flags = _flag_row(checks, closest_checks, result.supported)
            if flags:
                flagged_rows += 1
                for flag in flags:
                    print(f"  FLAG {question.id}: {flag}", file=sys.stderr)
            rows.append(
                {
                    "id": question.id,
                    "question": question.question,
                    "scope": question.scope,
                    "answer": _answer_text(result),
                    "checks": checks,
                    "closest": closest_checks,
                    "flags": flags,
                }
            )

        output = Path(args.output)
        write_report(output, rows, settings, flagged_rows)
        elapsed = time.monotonic() - started
        print(
            f"\naudited {len(rows)} questions in {elapsed:.1f}s; "
            f"{flagged_rows} flagged row(s); report: {output}",
            flush=True,
        )
        if flagged_rows:
            print(
                "citation audit FAILED: fix the flagged paths and re-run",
                file=sys.stderr,
            )
            return 1
        print("citation audit passed: every shown citation exists and links to text")
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
