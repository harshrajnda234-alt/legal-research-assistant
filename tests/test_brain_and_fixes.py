"""Tests for the Small Brain engine, bug fixes, and redesigned UI hooks."""

from __future__ import annotations

import numpy as np

from app import answer as answer_module
from app.answer import (
    REFUSAL_UNGROUNDED,
    _strip_marker,
    answer_question,
    decode_model_json,
    question_grounded,
    question_names_unknown_statute,
)
from app.brain import SmallBrain, normalize_question, split_section_clauses
from app.retrieval import (
    Retriever,
    SearchHit,
    SectionRecord,
    _canonicalize_search_query,
    find_direct_section_matches,
)
from app.threads import _label_for

from conftest import Browser


class _StubModel:
    """Deterministic unit-vector embedding stub based on keyword buckets."""

    def encode(self, texts, **kwargs):
        out = []
        for text in texts:
            tl = text.lower()
            vec = np.zeros(6, dtype=np.float32)
            if "identity" in tl or "theft" in tl or "66c" in tl or "password" in tl:
                vec[0] = 1.0
            if "breach" in tl or "intimate" in tl or "72" in tl or "fiduciary" in tl:
                vec[1] = 1.0
            if "negligent" in tl or "43a" in tl or "compensation" in tl or "sensitive" in tl:
                vec[2] = 1.0
            if "child" in tl or "guardian" in tl or "verifiable" in tl:
                vec[3] = 1.0
            if "intermediary" in tl or "third-party" in tl or "due diligence" in tl:
                vec[4] = 1.0
            if np.linalg.norm(vec) == 0:
                vec[5] = 1.0
            vec = vec / np.linalg.norm(vec)
            out.append(vec)
        return np.vstack(out).astype(np.float32)


def _make_stub_retriever(browser: Browser) -> Retriever:
    # Build a Retriever without downloading any HF weights by injecting _model.
    retriever = Retriever.__new__(Retriever)
    retriever.connection = browser.connection
    retriever.settings = browser.app.state.settings
    retriever.rrf_k = retriever.settings.retrieval.rrf_k
    retriever.candidate_k = retriever.settings.retrieval.candidate_k
    retriever._last_query_cache = None
    retriever._model = _StubModel()
    retriever.sections = {}
    for row in browser.connection.execute(
        """
        SELECT s.id, s.document_id, s.number, s.heading, s.body, s.parent,
               s.kind, d.slug, d.title, d.short_name, d.doc_type
        FROM sections s JOIN documents d ON d.id = s.document_id
        ORDER BY d.id, s.ordinal
        """
    ):
        retriever.sections[int(row["id"])] = SectionRecord(
            id=int(row["id"]),
            document_id=int(row["document_id"]),
            document_slug=str(row["slug"]),
            document_title=str(row["title"]),
            short_name=str(row["short_name"]),
            doc_type=str(row["doc_type"]),
            number=str(row["number"]),
            heading=str(row["heading"]),
            body=str(row["body"]),
            parent=row["parent"],
            kind=str(row["kind"]),
        )
    texts = [f"{s.short_name} {s.number}: {s.heading}\n{s.body}" for s in retriever.sections.values()]
    retriever._matrix = retriever._model.encode(texts)
    retriever._chunk_sections = np.asarray(list(retriever.sections.keys()), dtype=np.int64)
    return retriever


def test_full_dpdp_title_is_recognized_as_known_statute(browser: Browser) -> None:
    retriever = _make_stub_retriever(browser)
    assert (
        question_names_unknown_statute(
            "What are the penalties under the Digital Personal Data Protection Act, 2023?",
            retriever,
        )
        is None
    )
    assert (
        question_names_unknown_statute(
            "What does the Digital Personal Data Protection Rules, 2025 say about breach?",
            retriever,
        )
        is None
    )
    assert (
        question_names_unknown_statute(
            "Under the Income Tax Act, what is the penalty?",
            retriever,
        )
        == "income tax act"
    )


def test_direct_section_lookup_and_grounding(browser: Browser) -> None:
    retriever = _make_stub_retriever(browser)
    matches = find_direct_section_matches(retriever.sections, "43A")
    assert len(matches) == 1
    assert matches[0].number == "43A"
    assert question_grounded("43A", matches) is True

    # 4-digit years like 1963 or 2023 must not match section numbers
    assert find_direct_section_matches(retriever.sections, "Limitation Act, 1963") == []


def test_small_brain_synthesizes_caches_and_refuses_unknown(browser: Browser) -> None:
    retriever = _make_stub_retriever(browser)
    brain = SmallBrain(browser.connection, retriever, browser.app.state.settings)

    # First ask: clause synthesis -> saved to memory cache
    res1 = answer_question(
        "What is the punishment for identity theft under the IT Act?",
        retriever,
        browser.app.state.settings,
        browser.connection,
        user_id=browser.alice_id,
        brain=brain,
        answer_mode="fast",
    )
    assert res1.supported is True
    assert res1.mode_used == "small_brain"
    assert any(c.number == "66C" for c in res1.citations)
    assert "[IT Act s. 66C]" in res1.answer
    assert brain.stats["cached_answers"] == 1
    assert brain.stats["clauses"] > 0

    # Second ask (exact/paraphrase): served from brain_memory
    res2 = answer_question(
        "What is the punishment for identity theft under the IT Act",
        retriever,
        browser.app.state.settings,
        browser.connection,
        user_id=browser.alice_id,
        brain=brain,
        answer_mode="fast",
    )
    assert res2.supported is True
    assert res2.mode_used == "brain_memory"
    assert any(c.number == "66C" for c in res2.citations)

    # New SmallBrain instance loads persisted clauses & cache from SQLite
    brain_reloaded = SmallBrain(browser.connection, retriever, browser.app.state.settings)
    assert brain_reloaded.stats["cached_answers"] == 1
    assert brain_reloaded.stats["clauses"] == brain.stats["clauses"]

    # Unknown statute refused immediately by gate without hitting LLM
    res_unk = answer_question(
        "What is the penalty under the Companies Act for identity theft?",
        retriever,
        browser.app.state.settings,
        browser.connection,
        user_id=browser.alice_id,
        brain=brain,
        answer_mode="fast",
    )
    assert res_unk.supported is False
    assert res_unk.refusal_code == REFUSAL_UNGROUNDED
    assert "companies act" in (res_unk.refusal_reason or "").lower()


def test_decode_model_json_extracts_prose_wrapped_object() -> None:
    raw = 'Here is the JSON:\n{"answer": "x [IT Act s. 66C].", "citations": [{"doc": "IT Act", "section": "66C"}], "supported": true}\nThank you.'
    payload = decode_model_json(raw)
    assert payload["supported"] is True
    assert payload["citations"][0]["section"] == "66C"


def test_strip_marker_cleans_punctuation_spacing() -> None:
    cleaned = _strip_marker("Identity theft is punished [Bad s. 1].", "Bad s. 1")
    assert cleaned == "Identity theft is punished."


def test_get_home_validates_query_length_and_control_chars(browser: Browser) -> None:
    browser.login()
    too_long = "a" * 1001
    res_long = browser.client.get("/", params={"q": too_long})
    assert res_long.status_code == 400
    assert "1000 characters" in res_long.text

    res_ctrl = browser.client.get("/", params={"q": "bad\x00query"})
    assert res_ctrl.status_code == 400
    assert "control characters" in res_ctrl.text


def test_library_text_search_also_finds_section_number_and_schedule_label(browser: Browser) -> None:
    browser.login()
    res = browser.client.get("/library", params={"q": "66C", "mode": "text"})
    assert res.status_code == 200
    assert "IT Act s. 66C" in res.text

    assert _label_for("DPDP Act", "Schedule") == "DPDP Act, Schedule"
    assert _label_for("DPDP Rules", "First Schedule") == "DPDP Rules, First Schedule"
    assert _label_for("DPDP Rules", "7") == "DPDP Rules r. 7"


def test_original_ui_controls_and_settings(browser: Browser) -> None:
    browser.login()
    home = browser.client.get("/")
    assert home.status_code == 200
    assert 'id="effects-toggle"' in home.text
    assert 'id="theme-toggle"' not in home.text
    assert "Ask the" in home.text

    doc_page = browser.client.get("/library/it-act-2000")
    assert doc_page.status_code == 200
    assert 'class="chapter-tree"' in doc_page.text

    # Ensure settings page still hides literal "ollama" api_key
    settings_page = browser.client.get("/settings")
    assert settings_page.status_code == 200
    assert "ollama" not in settings_page.text.lower()


def test_canonicalize_search_query_shortens_full_bundled_titles() -> None:
    assert (
        _canonicalize_search_query(
            "What are the penalties under the Digital Personal Data Protection Act, 2023?"
        )
        == "What are the penalties under the DPDP Act?"
    )
    assert (
        _canonicalize_search_query(
            "What does the Information Technology Act, 2000 say about 43A?"
        )
        == "What does the IT Act say about 43A?"
    )
    assert (
        _canonicalize_search_query(
            "What do the Digital Personal Data Protection Rules, 2025 say?"
        )
        == "What do the DPDP Rules say?"
    )
    assert (
        _canonicalize_search_query(
            "What does the Companies Act, 2013 say about penalties?"
        )
        == "What does the Companies Act, 2013 say about penalties?"
    )


def test_original_ui_tokens_routes_and_safe_next(browser: Browser) -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    fabric_css = (root / "static/css/fabric.css").read_text(encoding="utf-8")
    fabric_js = (root / "static/js/fabric.js").read_text(encoding="utf-8")

    # Original theme tokens and fabric assets
    assert not (root / "static/css/app.css").exists()
    assert not (root / "static/js/app.js").exists()
    assert "body.fabric-disabled #fabric-canvas" in fabric_css
    assert "[255, 216, 58]" in fabric_js

    # Login screen & authenticated routes render cleanly with original header
    login_res = browser.client.get("/login")
    assert login_res.status_code == 200
    assert "Create account" in login_res.text
    assert "--bg: #0a0907" in login_res.text
    assert "--accent: #ffd83a" in login_res.text

    browser.login()
    for path in ("/", "/library", "/threads", "/evaluation", "/usage", "/settings"):
        res = browser.client.get(path)
        assert res.status_code == 200, path
        assert 'class="top"' in res.text
        assert 'id="effects-toggle"' in res.text
        assert 'id="theme-toggle"' not in res.text

    ask_res = browser.client.get("/")
    assert 'class="examples frost"' in ask_res.text
    assert 'class="prompt-chip"' not in ask_res.text

    lib_res = browser.client.get("/library")
    assert 'class="doc-card"' in lib_res.text

    # Static assets set no-cache revalidation headers
    css_res = browser.client.get("/static/css/fabric.css")
    assert css_res.status_code == 200
    assert "no-cache" in css_res.headers.get("cache-control", "")

    # safe_next rejects pasted whitespace URLs and auth self-loops
    from app.auth import safe_next

    assert safe_next("/library?q=43A") == "/library?q=43A"
    assert safe_next("/login%20in%20Firefox") == "/"
    assert safe_next("/login?next=/") == "/"
    assert safe_next("/register") == "/"
    assert safe_next("//evil.example.com") == "/"
