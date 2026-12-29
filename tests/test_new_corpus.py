"""End-to-end acceptance on a different, reviewer-style corpus file.

The fixture is a real one-page PDF with two sections, not a copy of any of the
four bundled Acts.  The test builds a registry around it, runs the real ingest
pipeline (with a deterministic embedding stub so the suite stays offline),
starts the real FastAPI app, registers a user, asks a question, follows the
citation link, and checks a refusal.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import sentence_transformers
import yaml
from fastapi.testclient import TestClient

from app.db import init_db
from app.ingest import run_ingest
from app.main import create_app
from app.settings import load_settings

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_data_act.pdf"


class FakeEmbeddingModel:
    """Deterministic four-dimensional vectors; no model download or network."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def encode(self, texts, **kwargs):
        values = np.ones((len(texts), 4), dtype=np.float32)
        return values


def _settings_file(tmp_path: Path) -> Path:
    shutil.copy(FIXTURE, tmp_path / "sample_data_act.pdf")
    registry = {
        "documents": [
            {
                "slug": "sample-data-act-2026",
                "title": "The Sample Data Act, 2026",
                "short_name": "Sample Data Act",
                "type": "act",
                "year": 2026,
                "pdf": "sample_data_act.pdf",
                "pages": [1, 1],
                "source_url": None,
                "source_note": "Synthetic reviewer-style acceptance fixture",
            }
        ]
    }
    (tmp_path / "documents.yaml").write_text(
        yaml.safe_dump(registry, sort_keys=False), encoding="utf-8"
    )
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        f"""\
app:
  database: {tmp_path / "library.db"}
  reports_dir: {tmp_path / "reports"}
  host: 127.0.0.1
  port: 8000
  allow_registration: true
corpus:
  registry: {tmp_path / "documents.yaml"}
embeddings:
  model: fake-embedding
  batch_size: 4
  chunk_tokens: 100
  chars_per_token: 4
llm:
  base_url: http://127.0.0.1:11434/v1
  api_key: ollama
  model: fake-model
  temperature: 0
  timeout_seconds: 5
retrieval:
  top_k: 5
  candidate_k: 10
  rrf_k: 60
  min_score: 0.0
  min_similarity: 0.0
""",
        encoding="utf-8",
    )
    return settings


def _csrf(client: TestClient, path: str) -> str:
    page = client.get(path)
    assert page.status_code == 200
    match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
    assert match
    return match.group(1)


def test_new_corpus_ingest_answer_link_and_refusal(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LEGAL_WARM_MODEL", "0")
    monkeypatch.setattr(
        sentence_transformers, "SentenceTransformer", FakeEmbeddingModel
    )
    settings_path = _settings_file(tmp_path)
    settings = load_settings(settings_path)
    totals = run_ingest(settings)
    assert totals["documents"] == 1
    assert totals["sections"] == 2
    assert totals["chunks"] > 0

    connection = init_db(settings.database)
    rows = connection.execute(
        "SELECT number, heading, body FROM sections ORDER BY ordinal"
    ).fetchall()
    assert [row["number"] for row in rows] == ["1", "2"]
    assert "Duty to notify a breach" == rows[1]["heading"]
    connection.close()

    application = create_app(settings_path)
    from app import answer as answer_module

    original = answer_module._call_model_raw
    with TestClient(application) as client:
        token = _csrf(client, "/register")
        registered = client.post(
            "/register",
            data={
                "username": "reviewer",
                "password": "review-pass-123",
                "csrf_token": token,
                "next": "/",
            },
            follow_redirects=False,
        )
        assert registered.status_code == 303

        answer_module._call_model_raw = lambda *args, **kwargs: {
            "answer": (
                "A data fiduciary must notify the Board and each affected data "
                "principal within twenty-four hours [Sample Data Act s. 2]."
            ),
            "citations": [{"doc": "Sample Data Act", "section": "2"}],
            "supported": True,
        }
        try:
            response = client.get(
                "/?q=When%20must%20a%20data%20fiduciary%20notify%20a%20breach%3F"
            )
        finally:
            answer_module._call_model_raw = original
        assert response.status_code == 200
        assert "Sample Data Act s. 2" in response.text
        link = re.search(r'href="(/section/\d+)"', response.text)
        assert link, response.text
        section_page = client.get(link.group(1))
        assert section_page.status_code == 200
        assert "Duty to notify a breach" in section_page.text

        answer_module._call_model_raw = lambda *args, **kwargs: {
            "answer": "",
            "citations": [],
            "supported": False,
        }
        try:
            refused = client.get("/?q=What%20is%20the%20GDPR%20fine%20for%20Google%3F")
        finally:
            answer_module._call_model_raw = original
        assert refused.status_code == 200
        assert "The library does not contain a provision that answers this" in refused.text
        assert "Closest provisions" in refused.text
