"""Gold-set evaluation: retrieval metrics and full-pipeline scoring.

The gold file is read-only input.  Nothing here changes retrieval thresholds,
the gold set, or the answer validator; this module measures what the configured
pipeline already does.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sqlite3
import statistics
import threading
import time
from typing import Any, Callable, Iterable, Sequence

import yaml
from openai import OpenAI

from app.answer import AnswerResult, section_label
from app.retrieval import Retriever, SectionRecord
from app.settings import AppSettings

GOLD_PATH = Path(__file__).resolve().parent.parent / "eval" / "gold_questions.yaml"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "eval" / "results.json"
MODEL_HELP = (
    "Start Ollama (ollama serve) and pull the configured model, or set a "
    "hosted endpoint in settings.yaml."
)


def load_shipped_results(path: Path = RESULTS_PATH) -> dict[str, Any] | None:
    """Read the release evaluation exported to ``eval/results.json``.

    Returns None when the file is absent or unreadable.  The values are shown
    read-only on the evaluation page, so a clean install still displays the
    shipped measured run even though the release database has no private
    evaluation history.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return None
    return payload


@dataclass(frozen=True)
class GoldQuestion:
    id: str
    question: str
    scope: str
    expected: tuple[dict[str, str], ...]

    @property
    def in_scope(self) -> bool:
        return self.scope == "in-scope"


@dataclass
class QuestionResult:
    question_id: str
    question: str
    scope: str
    expected: list[dict[str, str]]
    cited: list[dict[str, Any]]
    supported: bool
    refusal_code: str | None
    correct: bool
    latency_ms: int | None = None
    answer_id: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationJob:
    id: str
    user_id: int | None
    mode: str
    total: int
    completed: int = 0
    status: str = "running"
    current_question: str = ""
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    run_id: int | None = None
    error: str | None = None
    results: list[QuestionResult] = field(default_factory=list)
    cancel_event: threading.Event = field(
        default_factory=threading.Event, repr=False, compare=False
    )

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return round(max(0.0, end - self.started_at), 1)


def load_gold(path: Path = GOLD_PATH) -> list[GoldQuestion]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read gold questions at {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"gold questions at {path} are not valid YAML: {error}") from error
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise ValueError(f"{path} must contain a 'questions' list")
    questions: list[GoldQuestion] = []
    for index, item in enumerate(raw["questions"], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: question #{index} is not a mapping")
        question_id = str(item.get("id", "")).strip()
        text = str(item.get("question", "")).strip()
        scope = str(item.get("scope", "")).strip()
        if not question_id or not text or scope not in {"in-scope", "out-of-scope"}:
            raise ValueError(
                f"{path}: question #{index} needs id, question and a valid scope"
            )
        expected_raw = item.get("expected_sections")
        if not isinstance(expected_raw, list):
            raise ValueError(f"{path}: {question_id} expected_sections must be a list")
        expected: list[dict[str, str]] = []
        for entry in expected_raw:
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: {question_id} has a malformed expected section")
            document = str(entry.get("doc", "")).strip()
            number = str(entry.get("section", "")).strip()
            if not document or not number:
                raise ValueError(f"{path}: {question_id} has an incomplete expected section")
            expected.append(
                {"doc": document, "section": number, "label": f"{document} {number}"}
            )
        if scope == "in-scope" and not expected:
            raise ValueError(f"{path}: {question_id} is in-scope with no expected sections")
        if scope == "out-of-scope" and expected:
            raise ValueError(f"{path}: {question_id} is out-of-scope with expected sections")
        questions.append(
            GoldQuestion(
                id=question_id,
                question=text,
                scope=scope,
                expected=tuple(expected),
            )
        )
    return questions


def _pairs(items: Iterable[dict[str, Any]]) -> set[tuple[str, str]]:
    return {
        (str(item.get("doc", "")), str(item.get("section", "")))
        for item in items
    }


def _section_pair(section: SectionRecord) -> tuple[str, str]:
    return section.document_slug, section.number


def _percentile(values: Sequence[int | float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def retrieval_rankings(retriever: Retriever, question: str) -> dict[str, list[int]]:
    """Ranked section ids for the three retrievers, without any answer call."""
    hybrid = retriever.search(question, limit=retriever.candidate_k)
    return {
        "bm25": retriever.bm25_ranking(question),
        "vector": retriever.vector_ranking(question),
        "hybrid": [hit.section.id for hit in hybrid],
    }


def retrieval_metrics(
    retriever: Retriever,
    questions: Sequence[GoldQuestion],
    rankings: dict[str, dict[str, list[int]]],
) -> dict[str, Any]:
    """Recall@3, recall@5 and MRR per retriever over in-scope questions."""
    in_scope = [question for question in questions if question.in_scope]
    by_retriever: dict[str, Any] = {}
    for name in ("bm25", "vector", "hybrid"):
        recall3 = 0.0
        recall5 = 0.0
        reciprocal = 0.0
        full5 = 0
        for question in in_scope:
            expected = _pairs(question.expected)
            ordered = rankings[question.id][name]
            pairs = [_section_pair(retriever.sections[section_id]) for section_id in ordered]
            recall3 += len(expected & set(pairs[:3])) / len(expected)
            recall5 += len(expected & set(pairs[:5])) / len(expected)
            if expected <= set(pairs[:5]):
                full5 += 1
            first = next(
                (rank for rank, pair in enumerate(pairs, 1) if pair in expected),
                None,
            )
            if first is not None:
                reciprocal += 1.0 / first
        count = len(in_scope)
        by_retriever[name] = {
            "recall@3": round(recall3 / count, 4) if count else None,
            "recall@5": round(recall5 / count, 4) if count else None,
            "mrr": round(reciprocal / count, 4) if count else None,
            "full@5": round(full5 / count, 4) if count else None,
        }
    return {"mode": "retrieval", "questions": len(in_scope), "by_retriever": by_retriever}


def result_from_answer(
    question: GoldQuestion, answer: AnswerResult
) -> QuestionResult:
    cited = [
        {
            "doc": section.document_slug,
            "section": section.number,
            "label": section_label(section),
            "section_id": section.id,
        }
        for section in answer.citations
    ]
    expected = _pairs(question.expected)
    cited_pairs = _pairs(cited)
    correct = (
        answer.supported and expected <= cited_pairs
        if question.in_scope
        else not answer.supported
    )
    return QuestionResult(
        question_id=question.id,
        question=question.question,
        scope=question.scope,
        expected=list(question.expected),
        cited=cited,
        supported=answer.supported,
        refusal_code=answer.refusal_code,
        correct=correct,
        latency_ms=answer.latency_ms,
        answer_id=answer.answer_id,
        error=answer.error or answer.refusal_reason,
    )


def full_metrics(
    questions: Sequence[GoldQuestion], results: Sequence[QuestionResult]
) -> dict[str, Any]:
    """Compute the published full-pipeline metrics from stored results."""
    by_id = {question.id: question for question in questions}
    in_scope_results = [
        result for result in results if by_id[result.question_id].in_scope
    ]
    out_results = [
        result for result in results if not by_id[result.question_id].in_scope
    ]
    answered_in_scope = [result for result in in_scope_results if result.supported]

    any_expected = 0
    all_expected = 0
    for result in answered_in_scope:
        expected = _pairs(by_id[result.question_id].expected)
        cited = _pairs(result.cited)
        if expected & cited:
            any_expected += 1
        if expected <= cited:
            all_expected += 1

    cited_total = sum(len(result.cited) for result in results if result.supported)
    cited_expected = sum(
        len(_pairs(result.cited) & _pairs(by_id[result.question_id].expected))
        for result in results
        if result.supported
    )
    correctly_refused = sum(1 for result in out_results if not result.supported)
    latencies = [
        result.latency_ms
        for result in results
        if result.latency_ms is not None
    ]

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "mode": "full",
        "questions": len(results),
        "answered_in_scope": len(answered_in_scope),
        "citation_accuracy_any": ratio(any_expected, len(answered_in_scope)),
        "citation_accuracy_all": ratio(all_expected, len(answered_in_scope)),
        "citation_precision": ratio(cited_expected, cited_total),
        "out_of_scope": len(out_results),
        "correctly_refused_out": correctly_refused,
        "refusal_rate_out": ratio(correctly_refused, len(out_results)),
        "wrongly_refused_in": sum(
            1 for result in in_scope_results if not result.supported
        ),
        "wrongly_answered_out": sum(
            1 for result in out_results if result.supported
        ),
        "model_errors": sum(
            1 for result in results if result.refusal_code == "model_error"
        ),
        "median_latency_ms": (
            round(statistics.median(latencies), 1) if latencies else None
        ),
        "p95_latency_ms": _percentile(latencies, 0.95),
    }


def settings_snapshot(settings: AppSettings) -> dict[str, Any]:
    """Non-secret settings stored with a run; never contains an API key."""
    key_source = "configured" if settings.llm.api_key.strip() else "unset"
    return {
        "llm": {
            "base_url": settings.llm.base_url,
            "model": settings.llm.model,
            "temperature": settings.llm.temperature,
            "timeout_seconds": settings.llm.timeout_seconds,
            "api_key_source": key_source,
            "api_key_env": settings.llm.api_key_env
            or ("literal in settings.yaml" if settings.llm.api_key.strip() else None),
        },
        "embeddings": {"model": settings.embeddings.model},
        "retrieval": {
            "top_k": settings.retrieval.top_k,
            "candidate_k": settings.retrieval.candidate_k,
            "rrf_k": settings.retrieval.rrf_k,
            "min_score": settings.retrieval.min_score,
            "min_similarity": settings.retrieval.min_similarity,
        },
    }


def check_model(settings: AppSettings) -> tuple[bool, str]:
    """Quick reachability check used before a full run."""
    local = any(host in settings.llm.base_url for host in ("127.0.0.1", "localhost"))
    api_key = settings.llm.api_key.strip() or ("ollama" if local else "")
    if not api_key:
        return False, "llm.api_key is empty; set the environment variable named in settings.yaml"
    client = OpenAI(
        base_url=settings.llm.base_url,
        api_key=api_key,
        timeout=min(3.0, settings.llm.timeout_seconds),
        max_retries=0,
    )
    try:
        client.models.list()
    except Exception as error:
        return False, f"{error}. {MODEL_HELP}"
    return True, ""


def save_run(
    connection: sqlite3.Connection,
    *,
    user_id: int | None,
    mode: str,
    model: str | None,
    settings: dict[str, Any],
    metrics: dict[str, Any],
    results: Sequence[QuestionResult | dict[str, Any]],
    total: int,
    completed: int,
    status: str,
) -> int:
    cursor = connection.execute(
        """
        INSERT INTO eval_runs
            (user_id, mode, model, settings_json, metrics_json, results_json,
             total, completed, status, finished_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """,
        (
            user_id,
            mode,
            model,
            json.dumps(settings, ensure_ascii=False),
            json.dumps(metrics, ensure_ascii=False),
            json.dumps(
                [
                    result.to_dict()
                    if isinstance(result, QuestionResult)
                    else result
                    for result in results
                ],
                ensure_ascii=False,
            ),
            total,
            completed,
            status,
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def list_runs(
    connection: sqlite3.Connection, user_id: int | None, limit: int = 20
) -> list[dict[str, Any]]:
    if user_id is None:
        rows = connection.execute(
            "SELECT * FROM eval_runs WHERE user_id IS NULL "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    else:
        rows = connection.execute(
            "SELECT * FROM eval_runs WHERE user_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    runs: list[dict[str, Any]] = []
    for row in rows:
        run = dict(row)
        for key in ("settings_json", "metrics_json", "results_json"):
            try:
                run[key.removesuffix("_json")] = json.loads(str(run[key]))
            except json.JSONDecodeError:
                run[key.removesuffix("_json")] = {}
        runs.append(run)
    return runs


def compare_runs(
    latest: dict[str, Any] | None, previous: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Return comparable metric rows for the history panel."""
    if latest is None or previous is None or latest["mode"] != previous["mode"]:
        return []
    latest_metrics = latest["metrics"]
    previous_metrics = previous["metrics"]
    rows: list[dict[str, Any]] = []
    if latest["mode"] == "full":
        for key in (
            "citation_accuracy_any",
            "citation_accuracy_all",
            "citation_precision",
            "refusal_rate_out",
            "wrongly_refused_in",
            "wrongly_answered_out",
            "model_errors",
            "median_latency_ms",
            "p95_latency_ms",
        ):
            old = previous_metrics.get(key)
            new = latest_metrics.get(key)
            rows.append({"name": key, "previous": old, "latest": new, "delta": _delta(new, old)})
    else:
        for retriever in ("bm25", "vector", "hybrid"):
            for key in ("recall@3", "recall@5", "mrr"):
                old = previous_metrics.get("by_retriever", {}).get(retriever, {}).get(key)
                new = latest_metrics.get("by_retriever", {}).get(retriever, {}).get(key)
                rows.append(
                    {
                        "name": f"{retriever} {key}",
                        "previous": old,
                        "latest": new,
                        "delta": _delta(new, old),
                    }
                )
    return rows


def _delta(new: Any, old: Any) -> float | None:
    if isinstance(new, (int, float)) and isinstance(old, (int, float)):
        return round(float(new) - float(old), 4)
    return None


def run_full(
    questions: Sequence[GoldQuestion],
    answer_fn: Callable[[str], AnswerResult],
    *,
    on_progress: Callable[[int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[QuestionResult], str]:
    """Run questions sequentially.  Returns (results, status)."""
    results: list[QuestionResult] = []
    for index, question in enumerate(questions, start=1):
        if should_cancel is not None and should_cancel():
            return results, "cancelled"
        if on_progress is not None:
            on_progress(index, question.question)
        results.append(result_from_answer(question, answer_fn(question.question)))
    return results, "completed"
