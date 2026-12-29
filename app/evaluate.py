"""Command-line evaluation: ``python -m app.evaluate --mode retrieval|full``.

Retrieval mode is fast and calls no language model.  Full mode calls the
configured endpoint for each question and stores the run in ``eval_runs`` with
no user owner (the web evaluation screen stores runs per signed-in user).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

from app.answer import answer_question
from app.db import init_db
from app.evaluation import (
    MODEL_HELP,
    QuestionResult,
    check_model,
    full_metrics,
    load_gold,
    retrieval_metrics,
    retrieval_rankings,
    run_full,
    save_run,
    settings_snapshot,
)
from app.retrieval import Retriever
from app.settings import load_settings


def sample_questions(questions: list, limit: int | None) -> list:
    """Take a scope-stratified sample so refusals are represented."""
    if limit is None or limit >= len(questions):
        return questions
    in_scope = [question for question in questions if question.in_scope]
    out_scope = [question for question in questions if not question.in_scope]
    in_count = min(len(in_scope), max(1, round(limit * len(in_scope) / len(questions))))
    out_count = min(len(out_scope), max(0, limit - in_count))
    while in_count + out_count < limit and in_count < len(in_scope):
        in_count += 1
    while in_count + out_count < limit and out_count < len(out_scope):
        out_count += 1
    selected = {question.id for question in in_scope[:in_count]}
    selected.update(question.id for question in out_scope[:out_count])
    return [question for question in questions if question.id in selected]


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def print_retrieval(metrics: dict, results: list[dict]) -> None:
    print(
        f"{'retriever':10s} {'recall@3':>9s} {'recall@5':>9s} "
        f"{'MRR':>9s} {'full@5':>9s}"
    )
    print("-" * 52)
    for name in ("bm25", "vector", "hybrid"):
        row = metrics["by_retriever"][name]
        print(
            f"{name:10s} {_percent(row['recall@3']):>9s} "
            f"{_percent(row['recall@5']):>9s} {_percent(row['mrr']):>9s} "
            f"{_percent(row['full@5']):>9s}"
        )
    print()
    print(f"{'id':7s} {'question':52s} {'hybrid top 5':44s} hit")
    print("-" * 116)
    for result in results:
        ranked = ", ".join(
            f"{item['doc']} {item['section']}" for item in result["retrieved"]
        )
        expected = {
            (item["doc"], item["section"]) for item in result["expected"]
        }
        retrieved = {
            (item["doc"], item["section"]) for item in result["retrieved"]
        }
        print(
            f"{result['question_id']:7s} {result['question'][:52]:52s} "
            f"{ranked[:44]:44s} {'yes' if expected & retrieved else 'no'}"
        )


def print_full(metrics: dict, results: list[QuestionResult]) -> None:
    print("== Full pipeline summary ==")
    print(f"questions: {metrics['questions']}")
    print(f"answered in-scope: {metrics['answered_in_scope']}")
    print(f"citation accuracy (any): {_percent(metrics['citation_accuracy_any'])}")
    print(f"citation accuracy (all): {_percent(metrics['citation_accuracy_all'])}")
    print(f"citation precision:      {_percent(metrics['citation_precision'])}")
    print(f"refusal rate (out):      {_percent(metrics['refusal_rate_out'])}")
    print(f"wrongly refused in:      {metrics['wrongly_refused_in']}")
    print(f"wrongly answered out:    {metrics['wrongly_answered_out']}")
    print(f"model errors:            {metrics['model_errors']}")
    print(f"median latency:          {metrics['median_latency_ms']} ms")
    print(f"p95 latency:             {metrics['p95_latency_ms']} ms")
    print()
    print(
        f"{'id':7s} {'outcome':13s} {'cited':36s} {'expected':36s} "
        f"{'ok':3s} {'ms':>7s}"
    )
    print("-" * 108)
    for result in results:
        cited = ", ".join(item["label"] for item in result.cited) or "(none)"
        expected = ", ".join(
            f"{item['doc']} {item['section']}" for item in result.expected
        ) or "(none)"
        outcome = "answered" if result.supported else f"refused:{result.refusal_code or '?'}"
        print(
            f"{result.question_id:7s} {outcome[:13]:13s} {cited[:36]:36s} "
            f"{expected[:36]:36s} {'yes' if result.correct else 'no':3s} "
            f"{result.latency_ms if result.latency_ms is not None else 0:7d}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluate")
    parser.add_argument("--mode", choices=("retrieval", "full"), required=True)
    parser.add_argument(
        "--settings",
        default="settings.yaml",
        help="path to settings.yaml",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="scope-stratified sample size (all questions when omitted)",
    )
    args = parser.parse_args(argv)

    settings = load_settings(Path(args.settings))
    connection = init_db(settings.database)
    try:
        retriever = Retriever(connection, settings)
        if retriever.chunk_count == 0:
            print("no chunks found; run: python -m app.ingest", file=sys.stderr)
            return 1
        questions = sample_questions(load_gold(), args.limit)
        print(
            f"gold sample: {len(questions)} questions "
            f"({sum(1 for q in questions if q.in_scope)} in-scope, "
            f"{sum(1 for q in questions if not q.in_scope)} out-of-scope)",
            flush=True,
        )

        if args.mode == "retrieval":
            in_scope = [question for question in questions if question.in_scope]
            rankings = {
                question.id: retrieval_rankings(retriever, question.question)
                for question in in_scope
            }
            metrics = retrieval_metrics(retriever, questions, rankings)
            result_rows = [
                {
                    "question_id": question.id,
                    "question": question.question,
                    "expected": list(question.expected),
                    "retrieved": [
                        {
                            "doc": retriever.sections[section_id].document_slug,
                            "section": retriever.sections[section_id].number,
                        }
                        for section_id in rankings[question.id]["hybrid"][:5]
                    ],
                }
                for question in in_scope
            ]
            print_retrieval(metrics, result_rows)
            run_id = save_run(
                connection,
                user_id=None,
                mode="retrieval",
                model=settings.embeddings.model,
                settings=settings_snapshot(settings),
                metrics=metrics,
                results=[
                    {
                        "question_id": row["question_id"],
                        "question": row["question"],
                        "expected": row["expected"],
                        "retrieved": row["retrieved"],
                    }
                    for row in result_rows
                ],
                total=len(in_scope),
                completed=len(in_scope),
                status="completed",
            )
            print(f"\nstored run #{run_id}")
            return 0

        reachable, message = check_model(settings)
        if not reachable:
            print(f"model unreachable: {message}", file=sys.stderr)
            print(MODEL_HELP, file=sys.stderr)
            return 1

        started = time.monotonic()
        completed = {"count": 0}

        def progress(index: int, question: str) -> None:
            print(
                f"question {index}/{len(questions)}: {question[:70]}",
                file=sys.stderr,
                flush=True,
            )

        def answer(text: str):
            result = answer_question(
                text, retriever, settings, connection, user_id=None
            )
            completed["count"] += 1
            return result

        results, status = run_full(questions, answer, on_progress=progress)
        metrics = full_metrics(questions, results)
        print_full(metrics, results)
        print(f"elapsed: {time.monotonic() - started:.1f}s")
        run_id = save_run(
            connection,
            user_id=None,
            mode="full",
            model=settings.llm.model,
            settings=settings_snapshot(settings),
            metrics=metrics,
            results=results,
            total=len(questions),
            completed=len(results),
            status=status,
        )
        print(f"stored run #{run_id}")
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
