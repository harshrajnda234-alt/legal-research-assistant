"""Day 4 usage logging and read-only settings pages."""

from __future__ import annotations

from app import answer as answer_module
from app.answer import answer_question
from app.retrieval import SearchHit, SectionRecord

from conftest import Browser


def _section() -> SectionRecord:
    return SectionRecord(
        id=1,
        document_id=1,
        document_slug="it-act-2000",
        document_title="The Information Technology Act, 2000",
        short_name="IT Act",
        doc_type="act",
        number="66C",
        heading="Punishment for identity theft",
        body="Punishment for identity theft.",
        parent=None,
        kind="section",
    )


def _hit(score: float, similarity: float) -> SearchHit:
    return SearchHit(
        section=_section(),
        score=score,
        similarity=similarity,
        bm25_score=1.0,
        embedding_rank=1,
        bm25_rank=1,
    )


class _Retriever:
    def __init__(self, hit: SearchHit) -> None:
        self.hit = hit

    def search(self, question: str):
        return [self.hit]


def test_usage_and_settings_require_login(browser: Browser) -> None:
    for path in ("/usage", "/settings"):
        response = browser.client.get(path, follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"].startswith("/login")


def test_every_ask_writes_one_usage_row_with_reason_code(
    browser: Browser, monkeypatch
) -> None:
    browser.login()
    baseline = browser.connection.execute(
        "SELECT count(*) FROM usage_log WHERE event = 'ask'"
    ).fetchone()[0]

    low = answer_question(
        "Unique low-score question for usage?",
        _Retriever(_hit(0.1, 0.1)),
        browser.app.state.settings,
        browser.connection,
        user_id=browser.alice_id,
    )
    assert low.supported is False
    assert low.refusal_code == "low_score"

    def broken(question, hits, settings, retriever=None):
        raise answer_module.ModelUnavailable("connection refused")

    monkeypatch.setattr(answer_module, "_call_model", broken)
    error = answer_question(
        "Unique model-error question for usage?",
        _Retriever(_hit(0.99, 0.9)),
        browser.app.state.settings,
        browser.connection,
        user_id=browser.alice_id,
    )
    assert error.supported is False
    assert error.refusal_code == "model_error"

    rows = browser.connection.execute(
        """
        SELECT question_length, supported, refusal_code, latency_ms, model,
               answer_id
        FROM usage_log WHERE event = 'ask' ORDER BY id DESC LIMIT 2
        """
    ).fetchall()
    assert len(rows) == 2
    by_code = {row["refusal_code"]: row for row in rows}
    assert set(by_code) == {"low_score", "model_error"}
    assert by_code["low_score"]["question_length"] == len(
        "Unique low-score question for usage?"
    )
    assert by_code["low_score"]["answer_id"] is not None
    assert by_code["model_error"]["model"] == browser.app.state.settings.llm.model
    assert baseline + 2 == browser.connection.execute(
        "SELECT count(*) FROM usage_log WHERE event = 'ask'"
    ).fetchone()[0]


def test_usage_page_shows_codes_but_not_question_text(browser: Browser) -> None:
    browser.login()
    browser.connection.execute(
        """
        INSERT INTO usage_log
            (user_id, event, question_length, supported, refusal_code,
             latency_ms, model)
        VALUES (?, 'ask', 37, 0, 'no_valid_citation', 321, 'fake-model')
        """,
        (browser.alice_id,),
    )
    browser.connection.commit()
    page = browser.client.get("/usage")
    assert page.status_code == 200
    assert "no_valid_citation" in page.text
    assert "fake-model" in page.text
    assert "321 ms" in page.text
    assert "alice" in page.text
    assert "Unique low-score question" not in page.text
    assert "37" in page.text


def test_settings_page_is_read_only_and_never_shows_the_key(browser: Browser) -> None:
    browser.login()
    page = browser.client.get("/settings")
    assert page.status_code == 200
    assert "http://127.0.0.1:11434/v1" in page.text
    assert "qwen2.5:3b" in page.text
    assert "literal in settings.yaml" in page.text
    assert "ollama" not in page.text.lower()
    assert 'name="model"' not in page.text
    assert "<textarea" not in page.text
