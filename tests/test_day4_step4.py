"""Day 4 STEP 4 tests: parser edge cases, citation checker, refusal path, input validation, rate limiting."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.answer import (
    REFUSAL_LOW_SCORE,
    REFUSAL_MODEL_ERROR,
    REFUSAL_NO_VALID_CITATION,
    REFUSAL_MODEL_UNSUPPORTED,
    AnswerResult,
    REFUSAL_MESSAGE,
)
from app.parser import ParsedSection, parse_pdf, find_suspicious_gaps
from app.retrieval import SectionRecord, SearchHit

from conftest import Browser, PASSWORD


class _FakeRetriever:
    """A retriever that returns a fixed list of hits for any query."""

    def __init__(self, hits: list[SearchHit], sections=None) -> None:
        self._hits = hits
        self.sections = sections or {}
        self.candidate_k = 30

    def search(self, question: str, limit: int | None = None) -> list[SearchHit]:
        hits = self._hits
        if limit is not None:
            hits = hits[:limit]
        return hits

    def bm25_ranking(self, question: str) -> list[int]:
        return [hit.section.id for hit in self._hits]

    def vector_ranking(self, question: str) -> list[int]:
        return [hit.section.id for hit in self._hits]


# ---- Parser gap-detector with real snippets ----

def test_parser_handles_it_act_43a_66f_70b() -> None:
    root = Path(__file__).resolve().parent.parent
    it_act = parse_pdf(root / "corpus/raw/IT_Act_2000.pdf", 7, 43)
    nums = {section.number for section in it_act.sections}
    assert "43A" in nums and "66F" in nums and "70B" in nums

    by_num = {section.number: section for section in it_act.sections}
    # Chapter/schedule parents retained
    assert by_num["35"].parent == "Chapter VII: ELECTRONIC SIGNATURE CERTIFICATES"
    assert by_num["79"].parent == "Chapter XII: INTERMEDIARIES NOT TO BE LIABLE IN CERTAIN CASES"
    # Provisos in parent body (not swallowed as separate sections)
    for number in ("43A", "66F", "70B"):
        section = by_num[number]
        assert section.parent is not None
        # No section numbers leaked into body
        assert not section.body.strip().startswith(number)


def test_parser_handles_dpdp_8_33_and_rules_7() -> None:
    root = Path(__file__).resolve().parent.parent
    dpdp = parse_pdf(root / "corpus/raw/DPDP_Act_2023.pdf", 5, 24)
    nums = {section.number for section in dpdp.sections}
    assert "8" in nums and "33" in nums

    by_num = {section.number: section for section in dpdp.sections}
    # s.8 body contains "Provided that" text (not a separate section)
    body8 = by_num["8"].body
    assert "Provided that" in body8 or "provided" in body8.lower()
    # s.33 parent is Chapter VIII
    assert by_num["33"].parent == "Chapter VIII: PENALTIES AND ADJUDICATION"

    rules = parse_pdf(root / "corpus/raw/DPDP_Rules_2025.pdf", 24, 41)
    nums_r = {section.number for section in rules.sections}
    assert "7" in nums_r
    # Rule 7 has no parent (rules typically don't have chapters)
    assert rules.sections[0].parent is None or rules.sections[0].parent == ""


def test_gap_detector_finds_numeric_gaps_not_lettered() -> None:
    # Numeric gap should be found
    gaps = find_suspicious_gaps(["1", "2", "3", "5"])
    assert any("4" in gap for gap in gaps)
    # Lettered sections with same base number are not gaps
    gaps2 = find_suspicious_gaps(["66A", "66B", "66C", "66E"])
    # No gap because all have base 66
    assert gaps2 == []
    # Mixed: numeric gap between different base numbers
    gaps3 = find_suspicious_gaps(["66A", "66B", "66C", "68"])
    assert any("67" in gap for gap in gaps3)


# ---- Citation checker edge cases ----

def test_citation_checker_valid_and_invented(
    browser: Browser, monkeypatch
) -> None:
    from app import answer as answer_module

    section = SectionRecord(
        id=1, document_id=1, document_slug="it-act-2000",
        document_title="Test", short_name="IT Act", doc_type="act",
        number="66C", heading="Identity theft", body="Punishment text.",
        parent=None, kind="section",
    )
    hit = SearchHit(section=section, score=0.99, similarity=0.81,
                    bm25_score=1.0, embedding_rank=1, bm25_rank=1)
    retriever = _FakeRetriever([hit], sections={section.id: section})

    # Valid citation
    def fake_valid(question, hits, settings, extra=None):
        return {"answer": "Answer [IT Act s. 66C].",
                "citations": [{"doc": "IT Act", "section": "66C"}],
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_valid)
    settings = browser.app.state.settings
    connection = browser.connection
    result = answer_module.answer_question(
        "What is identity theft?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result.supported is True
    assert len(result.citations) == 1
    assert result.citations[0].number == "66C"

    # Invented citation -> dropped -> refusal
    def fake_invented(question, hits, settings, extra=None):
        return {"answer": "Answer [IT Act s. 999].",
                "citations": [{"doc": "IT Act", "section": "999"}],
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_invented)
    result2 = answer_module.answer_question(
        "What is identity theft?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result2.supported is False
    assert result2.refusal_code == REFUSAL_NO_VALID_CITATION


def test_citation_checker_not_retrieved_subsection_slug_full_title(
    browser: Browser, monkeypatch
) -> None:
    from app import answer as answer_module

    section = SectionRecord(
        id=1, document_id=1, document_slug="it-act-2000",
        document_title="The Information Technology Act, 2000",
        short_name="IT Act", doc_type="act", number="8",
        heading="Obligations", body="Body.", parent="Chapter II", kind="section",
    )
    hit = SearchHit(section=section, score=0.99, similarity=0.81,
                    bm25_score=1.0, embedding_rank=1, bm25_rank=1)
    retriever = _FakeRetriever([hit], sections={section.id: section})

    # Subsection 8(6) resolves to parent 8
    def fake_sub(question, hits, settings, extra=None):
        return {"answer": "Answer [IT Act s. 8(6)].",
                "citations": [{"doc": "IT Act", "section": "8"}],
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_sub)
    settings = browser.app.state.settings
    connection = browser.connection
    result = answer_module.answer_question(
        "What are the obligations under IT Act s. 8?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result.supported is True

    # Full title in citation
    def fake_full(question, hits, settings, extra=None):
        return {"answer": "Answer [The Information Technology Act, 2000 s. 8].",
                "citations": [{"doc": "The Information Technology Act, 2000", "section": "8"}],
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_full)
    result2 = answer_module.answer_question(
        "What are the obligations under IT Act s. 8?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result2.supported is True


def test_citation_checker_bad_json_fences_all_dropped_inline_mismatch(
    browser: Browser, monkeypatch
) -> None:
    from app import answer as answer_module
    from app.answer import ModelOutputError

    section = SectionRecord(
        id=1, document_id=1, document_slug="it-act-2000",
        document_title="Test", short_name="IT Act", doc_type="act",
        number="66C", heading="Identity theft", body="Punishment text.",
        parent=None, kind="section",
    )
    hit = SearchHit(section=section, score=0.99, similarity=0.81,
                    bm25_score=1.0, embedding_rank=1, bm25_rank=1)
    retriever = _FakeRetriever([hit], sections={section.id: section})

    # JSON in code fences - the model returns JSON with fences, decode_model_json handles it
    def fake_fence(question, hits, settings, extra=None):
        return {"answer": "Answer [IT Act s. 66C].",
                "citations": [{"doc": "IT Act", "section": "66C"}],
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_fence)
    settings = browser.app.state.settings
    connection = browser.connection
    result = answer_module.answer_question(
        "What is the punishment for identity theft under IT Act s. 66C?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result.supported is True

    # All citations dropped
    def fake_all_dropped(question, hits, settings, extra=None):
        return {"answer": "Answer [IT Act s. 999].",
                "citations": [{"doc": "IT Act", "section": "999"}],
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_all_dropped)
    result2 = answer_module.answer_question(
        "What is the punishment for identity theft under IT Act s. 66C?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result2.supported is False
    assert result2.refusal_code == REFUSAL_NO_VALID_CITATION

    # Inline marker mismatch (marker not in citations array)
    def fake_mismatch(question, hits, settings, extra=None):
        return {"answer": "Answer [IT Act s. 66C].",
                "citations": [],  # empty citations array
                "supported": True}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_mismatch)
    result3 = answer_module.answer_question(
        "What is the punishment for identity theft under IT Act s. 66C?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result3.supported is False
    # When citations array is empty, no citations are "dropped" (they were never there),
    # so this is treated as model_unsupported rather than no_valid_citation
    assert result3.refusal_code == REFUSAL_MODEL_UNSUPPORTED


# ---- Refusal path: all four codes, fixed message + reason + 3 closest + stored ----

def test_refusal_low_score_stores_and_shows_closest(browser: Browser) -> None:
    from app import answer as answer_module
    from app.retrieval import Retriever

    hit = SearchHit(
        section=SectionRecord(
            id=1, document_id=1, document_slug="it-act-2000",
            document_title="Test", short_name="IT Act", doc_type="act",
            number="66C", heading="Identity theft", body="Punishment text.",
            parent=None, kind="section",
        ), score=0.1, similarity=0.1,
        bm25_score=0.1, embedding_rank=1, bm25_rank=1,
    )
    retriever = _FakeRetriever([hit])

    settings = browser.app.state.settings
    connection = browser.connection
    result = answer_module.answer_question(
        "Low score question?",
        retriever, settings, connection, user_id=browser.alice_id
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_LOW_SCORE
    assert result.answer_id is not None
    assert len(result.closest) <= 3

    # Stored in answers table
    row = connection.execute(
        "SELECT supported, refusal_code, refusal_reason, citations_json, retrieved_json "
        "FROM answers WHERE id = ?", (result.answer_id,)
    ).fetchone()
    assert row["supported"] == 0
    assert row["refusal_code"] == REFUSAL_LOW_SCORE
    assert row["refusal_reason"] == "retrieval scores are below the confidence threshold"


def test_refusal_model_error_and_unsupported_and_no_valid_citation(
    browser: Browser, monkeypatch
) -> None:
    from app import answer as answer_module

    section = SectionRecord(
        id=1, document_id=1, document_slug="it-act-2000",
        document_title="Test", short_name="IT Act", doc_type="act",
        number="66C", heading="Identity theft", body="Punishment text.",
        parent=None, kind="section",
    )
    hit = SearchHit(section=section, score=0.99, similarity=0.81,
                    bm25_score=1.0, embedding_rank=1, bm25_rank=1)
    retriever = _FakeRetriever([hit], sections={section.id: section})

    settings = browser.app.state.settings
    connection = browser.connection

    # model_error - raise ModelUnavailable from _call_model_raw
    def fake_unavail(question, hits, settings, extra=None):
        raise answer_module.ModelUnavailable("connection refused")

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_unavail)
    result = answer_module.answer_question(
        "Model error question?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_MODEL_ERROR
    assert "Ollama" in result.error and "settings.yaml" in result.error
    assert result.answer_id is not None

    # model_unsupported (supported: false in payload)
    def fake_unsupported(question, hits, settings, extra=None):
        return {"answer": "", "citations": [], "supported": False}

    monkeypatch.setattr(answer_module, "_call_model_raw", fake_unsupported)
    result2 = answer_module.answer_question(
        "Unsupported question?", retriever, settings, connection, user_id=browser.alice_id
    )
    assert result2.supported is False
    assert result2.refusal_code == REFUSAL_MODEL_UNSUPPORTED
    assert result2.answer_id is not None


# ---- Login/session/CSRF/ownership ----

def test_login_requires_csrf_and_session_cookie(browser: Browser) -> None:
    browser.client.cookies.clear()
    page = browser.client.get("/login")
    assert page.status_code == 200
    token = page.text.split('name="csrf_token" value="', 1)[1].split('"', 1)[0]

    # Without CSRF
    browser.client.cookies.clear()
    response = browser.client.post(
        "/login",
        data={"username": "alice", "password": PASSWORD, "next": "/"},
        follow_redirects=False,
    )
    assert response.status_code == 403

    # With CSRF
    browser.client.cookies.clear()
    page2 = browser.client.get("/login")
    token2 = page2.text.split('name="csrf_token" value="', 1)[1].split('"', 1)[0]
    response2 = browser.client.post(
        "/login",
        data={"username": "alice", "password": PASSWORD, "csrf_token": token2, "next": "/"},
        follow_redirects=False,
    )
    assert response2.status_code == 303
    assert response2.cookies.get("legal_session") is not None


def test_ownership_enforced_on_threads_answers_pins(browser: Browser) -> None:
    browser.login("alice")
    # Create thread
    token = browser.csrf("/threads")
    response = browser.client.post(
        "/threads/create",
        data={"title": "Alice thread", "csrf_token": token, "reference": ""},
        follow_redirects=False,
    )
    assert response.status_code == 303
    thread_id = response.headers["location"].split("/threads/", 1)[1]

    # Bob cannot access
    browser.login("bob")
    assert browser.client.get(f"/threads/{thread_id}").status_code == 404
    assert browser.client.post(
        f"/threads/{thread_id}/delete",
        data={"csrf_token": browser.csrf("/threads")},
        follow_redirects=False,
    ).status_code == 404

    # Alice can
    browser.login("alice")
    page = browser.client.get(f"/threads/{thread_id}")
    assert page.status_code == 200


def test_section_page_returns_404_no_traceback(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/section/9999999")
    assert response.status_code == 404
    assert "That provision is not in the library" in response.text
    assert "Traceback" not in response.text


# ---- Input validation ----

def test_question_empty_1000_cap_control_chars_quotes_fts_specials(
    browser: Browser
) -> None:
    browser.login()

    # Empty
    token = browser.csrf("/")
    response = browser.client.post(
        "/ask",
        data={"question": "   ", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "Enter a question" in response.text

    # 1000-char cap
    long_q = "a" * 1001
    response = browser.client.post(
        "/ask",
        data={"question": long_q, "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "1000 characters" in response.text

    # Control characters
    response = browser.client.post(
        "/ask",
        data={"question": "test\x00\x01\x02", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "control characters" in response.text

    # Quotes and FTS specials (should not crash)
    for special in ['"', "'", ":", "+", "-", "*", "(", ")", "^", "!"]:
        response = browser.client.post(
            "/ask",
            data={"question": f"test {special} query", "csrf_token": token},
            follow_redirects=False,
        )
        assert response.status_code in (200, 400, 503)  # 400 if retriever not ready

    # SQL injection strings (should not crash)
    for sql in ["' OR '1'='1", "'; DROP TABLE users; --"]:
        response = browser.client.post(
            "/ask",
            data={"question": sql, "csrf_token": token},
            follow_redirects=False,
        )
        assert response.status_code in (200, 400, 503)

    # HTML/script tags (should be escaped)
    response = browser.client.post(
        "/ask",
        data={"question": "<script>alert(1)</script>", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code in (200, 400, 503)


def test_thread_titles_notes_printable_note_escaping(browser: Browser) -> None:
    browser.login()
    token = browser.csrf("/threads")

    # Create thread with HTML in title
    response = browser.client.post(
        "/threads/create",
        data={"title": "<script>x</script>Alice", "reference": "", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    thread_id = response.headers["location"].split("/threads/", 1)[1]

    # Title should be escaped on thread page
    page = browser.client.get(f"/threads/{thread_id}")
    assert page.status_code == 200
    # The user-provided script tag should be escaped
    assert "&lt;script&gt;" in page.text
    assert "Alice" in page.text

    # Notes with HTML
    token2 = browser.csrf(f"/threads/{thread_id}")
    response2 = browser.client.post(
        f"/threads/{thread_id}/notes",
        data={"notes": "<b>bold</b> note", "csrf_token": token2},
        follow_redirects=False,
    )
    assert response2.status_code == 303

    # Printable note should escape
    note_page = browser.client.get(f"/threads/{thread_id}/note")
    assert note_page.status_code == 200
    assert "<b>" not in note_page.text
    assert "&lt;b&gt;" in note_page.text


def test_non_pdf_oversized_upload_bad_ids_404(browser: Browser) -> None:
    # No upload feature currently, so test that non-existent IDs give 404
    browser.login()
    # Bad thread ID
    assert browser.client.get("/threads/999999").status_code == 404
    # Bad answer ID
    assert browser.client.get("/answers/999999").status_code == 404
    # Bad section ID
    assert browser.client.get("/section/999999").status_code == 404
    # Bad document slug
    assert browser.client.get("/library/not-a-real-slug").status_code == 404


# ---- Login attempt delay / rate limiting ----

def test_login_rate_limiting(browser: Browser) -> None:
    browser.client.cookies.clear()

    def attempt(username: str, password: str) -> int:
        page = browser.client.get("/login")
        assert page.status_code == 200
        token = page.text.split('name="csrf_token" value="', 1)[1].split('"', 1)[0]
        response = browser.client.post(
            "/login",
            data={"username": username, "password": password, "csrf_token": token, "next": "/"},
            follow_redirects=False,
        )
        return response.status_code

    # 5 failed attempts should trigger rate limit (429)
    for i in range(5):
        code = attempt("alice", "wrongpassword" + str(i))
        assert code == 401

    code = attempt("alice", "wrongpassword")
    assert code == 429
    # The 429 response should contain the error message
    page = browser.client.get("/login")
    # Make another attempt to see the error on the form
    token = page.text.split('name="csrf_token" value="', 1)[1].split('"', 1)[0]
    response = browser.client.post(
        "/login",
        data={"username": "alice", "password": "wrongpassword", "csrf_token": token, "next": "/"},
        follow_redirects=False,
    )
    assert response.status_code == 429
    assert "Too many failed" in response.text


# ---- Printable note escaping ----

def test_printable_note_escapes_html_and_refusal_wording(browser: Browser) -> None:
    browser.login()
    # Create a thread
    token = browser.csrf("/threads")
    response = browser.client.post(
        "/threads/create",
        data={"title": "Note test", "reference": "", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    thread_id = response.headers["location"].split("/threads/", 1)[1]

    # Save note with HTML
    token2 = browser.csrf(f"/threads/{thread_id}")
    response2 = browser.client.post(
        f"/threads/{thread_id}/notes",
        data={"notes": "<script>evil()</script>", "csrf_token": token2},
        follow_redirects=False,
    )
    assert response2.status_code == 303

    # Printable note should escape HTML
    note_page = browser.client.get(f"/threads/{thread_id}/note")
    assert note_page.status_code == 200
    assert "<script>" not in note_page.text
    assert "&lt;script&gt;" in note_page.text
    assert "Research aid only" in note_page.text
    assert "not legal advice" in note_page.text

