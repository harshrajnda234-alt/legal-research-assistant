"""Day 4 evaluation metrics and screens with fake retrievers and no network."""

from __future__ import annotations

from app.answer import AnswerResult
from app.evaluation import (
    EvaluationJob,
    GoldQuestion,
    compare_runs,
    full_metrics,
    list_runs,
    load_gold,
    result_from_answer,
    retrieval_metrics,
    save_run,
)
from app.retrieval import SearchHit, SectionRecord

from conftest import Browser


def _section(
    section_id: int,
    number: str,
    slug: str = "it-act-2000",
    short_name: str = "IT Act",
    doc_type: str = "act",
) -> SectionRecord:
    return SectionRecord(
        id=section_id,
        document_id=1,
        document_slug=slug,
        document_title="Test document",
        short_name=short_name,
        doc_type=doc_type,
        number=number,
        heading=f"Heading {number}",
        body=f"Body {number}",
        parent=None,
        kind="section",
    )


def _question(
    question_id: str,
    scope: str = "in-scope",
    expected: list[dict[str, str]] | None = None,
) -> GoldQuestion:
    entries = expected or []
    return GoldQuestion(
        id=question_id,
        question=f"Question {question_id}?",
        scope=scope,
        expected=tuple(entries),
    )


def _answer(
    question: GoldQuestion,
    citations: list[SectionRecord],
    supported: bool = True,
    code: str | None = None,
) -> AnswerResult:
    return AnswerResult(
        question=question.question,
        supported=supported,
        answer="Answer text." if supported else "",
        citations=citations,
        retrieved=[],
        refusal_reason=None if supported else "refused",
        refusal_code=code,
        model="fake",
        latency_ms=100,
    )


class _FakeRetriever:
    def __init__(self, sections: list[SectionRecord], rankings: dict[str, list[int]]):
        self.sections = {section.id: section for section in sections}
        self.rankings = rankings
        self.candidate_k = 30

    def search(self, question: str, limit: int | None = None):
        ids = self.rankings["hybrid"][: limit or len(self.rankings["hybrid"])]
        return [
            SearchHit(
                section=self.sections[section_id],
                score=1.0,
                similarity=0.9,
                bm25_score=1.0,
                embedding_rank=1,
                bm25_rank=1,
            )
            for section_id in ids
        ]

    def bm25_ranking(self, question: str) -> list[int]:
        return self.rankings["bm25"]

    def vector_ranking(self, question: str) -> list[int]:
        return self.rankings["vector"]


def test_gold_file_has_the_expected_shape() -> None:
    questions = load_gold()
    assert len(questions) == 40
    assert sum(1 for question in questions if question.in_scope) == 30
    assert len({question.id for question in questions}) == 40
    for question in questions:
        if question.in_scope:
            assert question.expected
        else:
            assert question.expected == ()


def test_retrieval_metrics_on_a_tiny_gold_set() -> None:
    sections = [_section(1, "1"), _section(2, "2"), _section(3, "3")]
    questions = [
        _question("q1", expected=[{"doc": "it-act-2000", "section": "1"}]),
        _question(
            "q2",
            expected=[
                {"doc": "it-act-2000", "section": "2"},
                {"doc": "it-act-2000", "section": "3"},
            ],
        ),
        _question("q3", scope="out-of-scope"),
    ]
    retriever = _FakeRetriever(
        sections,
        {
            "bm25": [1, 2, 3],
            "vector": [3, 2, 1],
            "hybrid": [2, 3, 1],
        },
    )
    rankings = {
        "q1": {"bm25": [1, 2, 3], "vector": [1, 2, 3], "hybrid": [1, 2, 3]},
        "q2": {"bm25": [1, 2, 3], "vector": [1, 3, 2], "hybrid": [1, 2, 3]},
    }
    metrics = retrieval_metrics(retriever, questions, rankings)
    assert metrics["questions"] == 2
    assert metrics["by_retriever"]["hybrid"]["recall@3"] == 1.0
    assert metrics["by_retriever"]["hybrid"]["recall@5"] == 1.0
    assert metrics["by_retriever"]["hybrid"]["mrr"] == 0.75
    assert metrics["by_retriever"]["vector"]["recall@5"] == 1.0
    assert metrics["by_retriever"]["bm25"]["full@5"] == 1.0


def test_full_metrics_all_correct_wrong_citation_and_refusals() -> None:
    section = _section(1, "66C")
    other = _section(2, "66D")
    questions = [
        _question("right", expected=[{"doc": "it-act-2000", "section": "66C"}]),
        _question("wrong-citation", expected=[{"doc": "it-act-2000", "section": "66C"}]),
        _question("wrongly-refused", expected=[{"doc": "it-act-2000", "section": "66C"}]),
        _question("out-answered", scope="out-of-scope"),
        _question("out-refused", scope="out-of-scope"),
    ]
    results = [
        result_from_answer(questions[0], _answer(questions[0], [section])),
        result_from_answer(questions[1], _answer(questions[1], [other])),
        result_from_answer(
            questions[2], _answer(questions[2], [], supported=False, code="low_score")
        ),
        result_from_answer(questions[3], _answer(questions[3], [section])),
        result_from_answer(
            questions[4],
            _answer(questions[4], [], supported=False, code="model_unsupported"),
        ),
    ]
    metrics = full_metrics(questions, results)
    assert metrics["questions"] == 5
    assert metrics["answered_in_scope"] == 2
    assert metrics["citation_accuracy_any"] == 0.5
    assert metrics["citation_accuracy_all"] == 0.5
    assert metrics["citation_precision"] == 0.3333
    assert metrics["wrongly_refused_in"] == 1
    assert metrics["wrongly_answered_out"] == 1
    assert metrics["refusal_rate_out"] == 0.5
    assert [result.correct for result in results] == [True, False, False, False, True]


def test_full_metrics_are_empty_safe() -> None:
    metrics = full_metrics([], [])
    assert metrics["questions"] == 0
    assert metrics["citation_accuracy_any"] is None
    assert metrics["citation_precision"] is None
    assert metrics["refusal_rate_out"] is None
    assert metrics["median_latency_ms"] is None


def test_evaluation_page_requires_login_and_renders_empty_state(browser: Browser) -> None:
    response = browser.client.get("/evaluation", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login")

    browser.login()
    page = browser.client.get("/evaluation")
    assert page.status_code == 200
    assert "40-question gold set" in page.text
    assert "No evaluation runs yet" in page.text


def test_retrieval_run_is_stored_and_rendered(
    browser: Browser, monkeypatch
) -> None:
    browser.login()
    section = _section(1, "66C")
    retriever = _FakeRetriever(
        [section],
        {"bm25": [1], "vector": [1], "hybrid": [1]},
    )
    browser.app.state.retriever = retriever
    questions = [
        _question("tiny", expected=[{"doc": "it-act-2000", "section": "66C"}]),
        _question("out", scope="out-of-scope"),
    ]
    monkeypatch.setattr("app.main.load_gold", lambda: questions)

    token = browser.csrf("/evaluation")
    response = browser.client.post(
        "/evaluation/start",
        data={"mode": "retrieval", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("/evaluation?run=")
    run_id = int(response.headers["location"].split("run=", 1)[1])
    run = browser.connection.execute(
        "SELECT mode, status, user_id, total, completed FROM eval_runs WHERE id = ?",
        (run_id,),
    ).fetchone()
    assert dict(run) == {
        "mode": "retrieval",
        "status": "completed",
        "user_id": browser.alice_id,
        "total": 1,
        "completed": 1,
    }
    page = browser.client.get(f"/evaluation?run={run_id}")
    assert page.status_code == 200
    assert f"Stored run #{run_id}" in page.text
    assert "hybrid" in page.text
    assert "recall@5" in page.text


def test_evaluation_full_run_screen_reports_citation_accuracy_and_refusal_rate(
    browser: Browser,
) -> None:
    browser.login()
    run_id = save_run(
        browser.connection,
        user_id=browser.alice_id,
        mode="full",
        model="fake",
        settings={},
        metrics={
            "mode": "full",
            "questions": 2,
            "answered_in_scope": 1,
            "citation_accuracy_any": 1.0,
            "citation_accuracy_all": 1.0,
            "citation_precision": 1.0,
            "out_of_scope": 1,
            "correctly_refused_out": 1,
            "refusal_rate_out": 1.0,
            "wrongly_refused_in": 0,
            "wrongly_answered_out": 0,
            "model_errors": 0,
            "median_latency_ms": 100,
            "p95_latency_ms": 100,
        },
        results=[
            {
                "question_id": "gq-01",
                "question": "Question?",
                "scope": "in-scope",
                "expected": [
                    {"doc": "it-act-2000", "section": "66C", "label": "IT Act s. 66C"}
                ],
                "cited": [
                    {"doc": "it-act-2000", "section": "66C", "label": "IT Act s. 66C"}
                ],
                "supported": True,
                "refusal_code": None,
                "correct": True,
                "latency_ms": 100,
                "answer_id": None,
                "error": None,
            }
        ],
        total=2,
        completed=2,
        status="completed",
    )
    page = browser.client.get(f"/evaluation?run={run_id}")
    assert page.status_code == 200
    assert "Citation accuracy (any)" in page.text
    assert "Citation accuracy (all)" in page.text
    assert "Refusal rate (out-of-scope)" in page.text
    assert "Citation precision" in page.text
    assert "100.00%" in page.text


def test_evaluation_page_shows_shipped_results_from_json_file(
    browser: Browser, monkeypatch
) -> None:
    browser.login()
    shipped = {
        "generated_at": "2026-12-11 12:00 UTC",
        "run": {
            "id": 42,
            "created_at": "2026-12-11 11:00:00",
            "model": "qwen2.5:3b",
            "status": "completed",
            "completed": 40,
            "total": 40,
        },
        "target": {
            "metric": "citation_accuracy_any",
            "minimum": 0.8,
            "passed": True,
        },
        "metrics": {
            "citation_accuracy_any": 0.875,
            "citation_accuracy_all": 0.75,
            "citation_precision": 0.9,
            "out_of_scope": 10,
            "refusal_rate_out": 0.9,
            "wrongly_refused_in": 1,
            "wrongly_answered_out": 1,
            "model_errors": 0,
            "median_latency_ms": 52000,
            "p95_latency_ms": 110000,
        },
    }
    monkeypatch.setattr("app.main.load_shipped_results", lambda: shipped)
    page = browser.client.get("/evaluation")
    assert page.status_code == 200
    assert "Shipped full-pipeline result" in page.text
    assert "87.50%" in page.text
    assert "90.00%" in page.text
    assert "PASS" in page.text


def test_evaluation_progress_and_cancel_are_owner_only(browser: Browser) -> None:
    job = EvaluationJob(id="job-owner", user_id=browser.alice_id, mode="full", total=3)
    browser.app.state.evaluation_jobs[job.id] = job

    browser.login("bob")
    assert browser.client.get("/evaluation/progress/job-owner").status_code == 404
    token = browser.csrf("/evaluation")
    assert (
        browser.client.post(
            f"/evaluation/{job.id}/cancel",
            data={"csrf_token": token},
            follow_redirects=False,
        ).status_code
        == 404
    )

    browser.login("alice")
    progress = browser.client.get("/evaluation/progress/job-owner")
    assert progress.status_code == 200
    assert progress.json()["total"] == 3
    token = browser.csrf("/evaluation")
    cancelled = browser.client.post(
        f"/evaluation/{job.id}/cancel",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert cancelled.status_code == 303
    assert job.cancel_event.is_set()


def test_stored_answer_is_owner_only(browser: Browser) -> None:
    cursor = browser.connection.execute(
        """
        INSERT INTO answers
            (user_id, question, answer, supported, citations_json, retrieved_json)
        VALUES (?, ?, ?, 1, '[]', '[]')
        """,
        (browser.alice_id, "Alice question", "Alice answer"),
    )
    browser.connection.commit()
    answer_id = int(cursor.lastrowid)

    browser.login("bob")
    assert browser.client.get(f"/answers/{answer_id}").status_code == 404

    browser.login("alice")
    page = browser.client.get(f"/answers/{answer_id}")
    assert page.status_code == 200
    assert "Alice question" in page.text


def test_run_history_and_comparison_use_stored_metrics(browser: Browser) -> None:
    runs = list_runs(browser.connection, browser.alice_id)
    assert runs == []
    previous = {
        "mode": "retrieval",
        "metrics": {
            "by_retriever": {
                "hybrid": {"recall@3": 0.5, "recall@5": 0.5, "mrr": 0.5}
            }
        },
    }
    latest = {
        "mode": "retrieval",
        "metrics": {
            "by_retriever": {
                "hybrid": {"recall@3": 0.75, "recall@5": 0.8, "mrr": 0.6}
            }
        },
    }
    rows = compare_runs(latest, previous)
    hybrid_recall = next(row for row in rows if row["name"] == "hybrid recall@3")
    assert hybrid_recall["delta"] == 0.25
    assert compare_runs(latest, {**previous, "mode": "full"}) == []


def test_wrongly_refused_result_keeps_its_reason_code() -> None:
    question = _question("q", expected=[{"doc": "it-act-2000", "section": "1"}])
    answer = _answer(question, [], supported=False, code="no_valid_citation")
    answer.answer_id = None
    result = result_from_answer(question, answer)
    assert result.correct is False
    assert result.answer_id is None
    assert result.refusal_code == "no_valid_citation"
