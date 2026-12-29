#!/usr/bin/env python3
"""Export the latest full-pipeline evaluation run to eval/results.json and eval/RESULTS.md.

The evaluation itself is produced by the real pipeline::

    .venv/bin/python -m app.evaluate --mode full

This exporter only reads the stored ``eval_runs`` row; it never changes
metrics.  Use ``--run-id`` to export an earlier run.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import init_db  # noqa: E402
from app.evaluation import list_runs  # noqa: E402
from app.settings import load_settings  # noqa: E402

TARGET = 0.80


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _number(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default="settings.yaml")
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--json", default=str(ROOT / "eval" / "results.json"))
    parser.add_argument("--markdown", default=str(ROOT / "eval" / "RESULTS.md"))
    args = parser.parse_args(argv)

    settings = load_settings(Path(args.settings))
    connection = init_db(settings.database)
    try:
        runs = [run for run in list_runs(connection, None, limit=100) if run["mode"] == "full"]
        if args.run_id is not None:
            runs = [run for run in runs if int(run["id"]) == args.run_id]
        if not runs:
            print(
                "no full-pipeline run found; run: "
                ".venv/bin/python -m app.evaluate --mode full",
                file=sys.stderr,
            )
            return 1
        run = runs[0]
        metrics = run["metrics"]
        results = run["results"]
        generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        target_pass = (
            metrics.get("citation_accuracy_any") is not None
            and metrics["citation_accuracy_any"] >= TARGET
        )

        payload = {
            "app": "IT & Data Law Library",
            "version": "1.0.0",
            "generated_at": generated,
            "run": {
                "id": run["id"],
                "created_at": run["created_at"],
                "mode": run["mode"],
                "model": run["model"],
                "status": run["status"],
                "completed": run["completed"],
                "total": run["total"],
            },
            "settings": run.get("settings", {}),
            "target": {"metric": "citation_accuracy_any", "minimum": TARGET, "passed": target_pass},
            "metrics": metrics,
            "questions": results,
        }
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        lines = [
            "# Evaluation results",
            "",
            f"Generated from stored run #{run['id']} on {generated}.",
            "These numbers are the output of the real configured model; nothing is",
            "hand-entered or tuned after the run.",
            "",
            "## Run",
            "",
            f"- Mode: `{run['mode']}`",
            f"- Model: `{run['model']}`",
            f"- Stored at: `{run['created_at']}`",
            f"- Completed: {run['completed']} of {run['total']} questions",
            f"- Status: `{run['status']}`",
            "",
            "## Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Citation accuracy (any expected section cited) | {_number(metrics.get('citation_accuracy_any'))} |",
            f"| Citation accuracy (all expected sections cited) | {_number(metrics.get('citation_accuracy_all'))} |",
            f"| Citation precision | {_number(metrics.get('citation_precision'))} |",
            f"| Out-of-scope refusal rate | {_number(metrics.get('refusal_rate_out'))} |",
            f"| Wrongly refused in-scope | {metrics.get('wrongly_refused_in', '—')} |",
            f"| Wrongly answered out-of-scope | {metrics.get('wrongly_answered_out', '—')} |",
            f"| Model errors | {metrics.get('model_errors', '—')} |",
            f"| Median latency | {metrics.get('median_latency_ms', '—')} ms |",
            f"| 95th percentile latency | {metrics.get('p95_latency_ms', '—')} ms |",
            "",
            f"**Release target:** citation accuracy (any) ≥ {TARGET:.0%} — "
            f"**{'PASS' if target_pass else 'FAIL'}** "
            f"({_pct(metrics.get('citation_accuracy_any'))}).",
            "",
            "## Per-question results",
            "",
            "| ID | Scope | Question | Expected | Cited | Outcome | Correct | Latency |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for result in results:
            expected = ", ".join(
                f"{item.get('doc')} {item.get('section')}"
                for item in result.get("expected", [])
            ) or "—"
            cited = ", ".join(
                item.get("label") or f"{item.get('doc')} {item.get('section')}"
                for item in result.get("cited", [])
            ) or "—"
            outcome = "answered" if result.get("supported") else (
                "refused" + (f" ({result['refusal_code']})" if result.get("refusal_code") else "")
            )
            question = str(result.get("question", "")).replace("|", "\\|")
            latency = (
                f"{result['latency_ms']} ms"
                if result.get("latency_ms") is not None
                else "—"
            )
            lines.append(
                f"| {result.get('question_id')} | {result.get('scope')} | {question} | "
                f"{expected} | {cited} | {outcome} | "
                f"{'yes' if result.get('correct') else 'no'} | {latency} |"
            )
        lines.extend(
            [
                "",
                "## Reproduce",
                "",
                "```bash",
                ".venv/bin/python -m app.evaluate --mode full",
                ".venv/bin/python scripts/export_eval_results.py",
                "```",
                "",
            ]
        )
        markdown_path = Path(args.markdown)
        markdown_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"exported run #{run['id']} to {json_path} and {markdown_path}")
        if not target_pass:
            print(
                f"citation accuracy {_pct(metrics.get('citation_accuracy_any'))} "
                f"is below the {TARGET:.0%} target",
                file=sys.stderr,
            )
            return 1
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
