"""Integration tests: full pipeline with mocked LLM, settings, db, retrieval, answer."""

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from app.answer import (
    AnswerResult,
    ModelOutputError,
    ModelUnavailable,
    answer_question,
    validate_payload,
)
from app.db import connect, init_db
from app.retrieval import Retriever, SearchHit, SectionRecord
from app.settings import AppSettings, EmbeddingSettings, LLMSettings, RetrievalSettings, load_settings


def _make_section(
    number: str = "8",
    slug: str = "dpdp-act-2023",
    section_id: int = 42,
    doc_type: str = "act",
    short_name: str = "DPDP Act",
    heading: str = "General obligations",
    body: str = "Body text.",
) -> SectionRecord:
    return SectionRecord(
        id=section_id,
        document_id=2,
        document_slug=slug,
        document_title="The Digital Personal Data Protection Act, 2023",
        short_name=short_name,
        doc_type=doc_type,
        number=number,
        heading=heading,
        body=body,
        parent="Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
        kind="section",
    )


def _make_hit(section: SectionRecord, score: float = 0.99, similarity: float = 0.81) -> SearchHit:
    return SearchHit(
        section=section,
        score=score,
        similarity=similarity,
        bm25_score=8.3,
        embedding_rank=1,
        bm25_rank=1,
    )


def test_answer_question_refusal_persists_to_db(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    section = _make_section()
    hit = _make_hit(section, score=0.5, similarity=0.5)

    from app.settings import RetrievalSettings

    settings = __import__("app.settings", fromlist=["AppSettings"]).AppSettings(
        project_root=Path("."),
        database=tmp_path / "test.db",
        reports_dir=tmp_path / "reports",
        registry=Path("corpus/documents.yaml"),
        host="127.0.0.1",
        port=8000,
        embeddings=__import__("app.settings", fromlist=["EmbeddingSettings"]).EmbeddingSettings(
            model="x", batch_size=1, chunk_tokens=400, chars_per_token=4
        ),
        llm=__import__("app.settings", fromlist=["LLMSettings"]).LLMSettings(
            base_url="http://x", api_key="k", model="m", temperature=0, timeout_seconds=10
        ),
        retrieval=RetrievalSettings(
            top_k=5, candidate_k=30, rrf_k=60, min_score=0.75, min_similarity=0.70
        ),
    )

    # Create a fake retriever that returns low-score hits
    class FakeRetriever:
        def search(self, question):
            return [hit]

    result = answer_question("GDPR fine for Google?", FakeRetriever(), settings, connection)
    assert result.supported is False
    assert "below the confidence threshold" in result.refusal_reason

    # Verify it was persisted
    row = connection.execute(
        "SELECT supported, refusal_reason FROM answers WHERE id = 1"
    ).fetchone()
    assert row["supported"] == 0
    assert "below the confidence threshold" in row["refusal_reason"]
    usage = connection.execute("SELECT count(*) FROM usage_log").fetchone()[0]
    assert usage == 1


def test_answer_question_supported_persists_citations(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    section = _make_section()
    hit = _make_hit(section, score=0.99, similarity=0.81)

    settings = __import__("app.settings", fromlist=["AppSettings"]).AppSettings(
        project_root=Path("."),
        database=tmp_path / "test.db",
        reports_dir=tmp_path / "reports",
        registry=Path("corpus/documents.yaml"),
        host="127.0.0.1",
        port=8000,
        embeddings=__import__("app.settings", fromlist=["EmbeddingSettings"]).EmbeddingSettings(
            model="x", batch_size=1, chunk_tokens=400, chars_per_token=4
        ),
        llm=__import__("app.settings", fromlist=["LLMSettings"]).LLMSettings(
            base_url="http://x", api_key="k", model="m", temperature=0, timeout_seconds=10
        ),
        retrieval=__import__("app.settings", fromlist=["RetrievalSettings"]).RetrievalSettings(
            top_k=5, candidate_k=30, rrf_k=60, min_score=0.75, min_similarity=0.70
        ),
    )

    class FakeRetriever:
        def search(self, question):
            return [hit]

    # Mock _call_model to return a valid supported answer
    from app import answer as answer_module

    original_call = answer_module._call_model

    def fake_call(question, hits, settings, retriever=None):
        return AnswerResult(
            question=question,
            supported=True,
            answer="The Board must be intimated [DPDP Act s. 8].",
            citations=[section],
            retrieved=hits,
            refusal_reason=None,
            model="m",
            dropped_citations=0,
        )

    answer_module._call_model = fake_call
    try:
        result = answer_question("What does s. 8 say?", FakeRetriever(), settings, connection)
    finally:
        answer_module._call_model = original_call

    assert result.supported is True
    assert result.citations[0].id == 42

    row = connection.execute(
        "SELECT citations_json FROM answers WHERE id = 1"
    ).fetchone()
    citations = json.loads(row["citations_json"])
    assert citations[0]["section_id"] == 42


def test_model_unavailable_is_persisted_as_error(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    section = _make_section()
    hit = _make_hit(section, score=0.99, similarity=0.81)

    settings = __import__("app.settings", fromlist=["AppSettings"]).AppSettings(
        project_root=Path("."),
        database=tmp_path / "test.db",
        reports_dir=tmp_path / "reports",
        registry=Path("corpus/documents.yaml"),
        host="127.0.0.1",
        port=8000,
        embeddings=__import__("app.settings", fromlist=["EmbeddingSettings"]).EmbeddingSettings(
            model="x", batch_size=1, chunk_tokens=400, chars_per_token=4
        ),
        llm=__import__("app.settings", fromlist=["LLMSettings"]).LLMSettings(
            base_url="http://x", api_key="k", model="m", temperature=0, timeout_seconds=10
        ),
        retrieval=__import__("app.settings", fromlist=["RetrievalSettings"]).RetrievalSettings(
            top_k=5, candidate_k=30, rrf_k=60, min_score=0.75, min_similarity=0.70
        ),
    )

    class FakeRetriever:
        def search(self, question):
            return [hit]

    from app import answer as answer_module

    original_call = answer_module._call_model

    def fake_call(question, hits, settings, retriever=None):
        raise ModelUnavailable("service down")

    answer_module._call_model = fake_call
    try:
        result = answer_question("Question?", FakeRetriever(), settings, connection)
    finally:
        answer_module._call_model = original_call

    assert result.supported is False
    assert "service down" in result.error
    assert "Ollama" in result.error and "settings.yaml" in result.error
    row = connection.execute("SELECT refusal_reason FROM answers WHERE id = 1").fetchone()
    assert "service down" in row["refusal_reason"]


def test_model_output_error_is_persisted_as_refusal(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    section = _make_section()
    hit = _make_hit(section, score=0.99, similarity=0.81)

    settings = __import__("app.settings", fromlist=["AppSettings"]).AppSettings(
        project_root=Path("."),
        database=tmp_path / "test.db",
        reports_dir=tmp_path / "reports",
        registry=Path("corpus/documents.yaml"),
        host="127.0.0.1",
        port=8000,
        embeddings=__import__("app.settings", fromlist=["EmbeddingSettings"]).EmbeddingSettings(
            model="x", batch_size=1, chunk_tokens=400, chars_per_token=4
        ),
        llm=__import__("app.settings", fromlist=["LLMSettings"]).LLMSettings(
            base_url="http://x", api_key="k", model="m", temperature=0, timeout_seconds=10
        ),
        retrieval=__import__("app.settings", fromlist=["RetrievalSettings"]).RetrievalSettings(
            top_k=5, candidate_k=30, rrf_k=60, min_score=0.75, min_similarity=0.70
        ),
    )

    class FakeRetriever:
        def search(self, question):
            return [hit]

    from app import answer as answer_module

    original_call = answer_module._call_model

    def fake_call(question, hits, settings, retriever=None):
        raise ModelOutputError("citation not retrieved")

    answer_module._call_model = fake_call
    try:
        result = answer_question("Question?", FakeRetriever(), settings, connection)
    finally:
        answer_module._call_model = original_call

    assert result.supported is False
    assert "citation not retrieved" in result.refusal_reason


def test_empty_hits_results_in_refusal(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")

    settings = __import__("app.settings", fromlist=["AppSettings"]).AppSettings(
        project_root=Path("."),
        database=tmp_path / "test.db",
        reports_dir=tmp_path / "reports",
        registry=Path("corpus/documents.yaml"),
        host="127.0.0.1",
        port=8000,
        embeddings=__import__("app.settings", fromlist=["EmbeddingSettings"]).EmbeddingSettings(
            model="x", batch_size=1, chunk_tokens=400, chars_per_token=4
        ),
        llm=__import__("app.settings", fromlist=["LLMSettings"]).LLMSettings(
            base_url="http://x", api_key="k", model="m", temperature=0, timeout_seconds=10
        ),
        retrieval=__import__("app.settings", fromlist=["RetrievalSettings"]).RetrievalSettings(
            top_k=5, candidate_k=30, rrf_k=60, min_score=0.75, min_similarity=0.70
        ),
    )

    class FakeRetriever:
        def search(self, question):
            return []

    result = answer_question("Question?", FakeRetriever(), settings, connection)
    assert result.supported is False
    assert result.refusal_reason == "retrieval scores are below the confidence threshold"


def test_load_settings_from_yaml_file(tmp_path) -> None:
    content = """app:
  database: data/library.db
  reports_dir: corpus/reports
  host: 127.0.0.1
  port: 8000
corpus:
  registry: corpus/documents.yaml
embeddings:
  model: BAAI/bge-small-en-v1.5
  batch_size: 32
  chunk_tokens: 400
  chars_per_token: 4
llm:
  base_url: http://127.0.0.1:11434/v1
  api_key: ollama
  model: qwen2.5:3b
  temperature: 0
  timeout_seconds: 420
retrieval:
  top_k: 5
  candidate_k: 30
  rrf_k: 60
  min_score: 0.75
  min_similarity: 0.70
"""
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(content, encoding="utf-8")
    settings = load_settings(settings_path)
    assert isinstance(settings, AppSettings)
    assert settings.port == 8000
    assert settings.host == "127.0.0.1"
