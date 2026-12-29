"""Shared fixtures for the browser-facing Day 3 tests.

The fixture builds a small, realistic corpus in a temporary database so the
suite never mutates the real ``data/library.db`` and never loads the embedding
model or an LLM.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("LEGAL_SESSION_SECRET", "test-session-secret-do-not-use")
os.environ.setdefault("LEGAL_WARM_MODEL", "0")

from app.main import create_app  # noqa: E402
from app.users import create_user  # noqa: E402

PASSWORD = "correct horse battery staple"

SETTINGS = """\
app:
  database: {database}
  reports_dir: {reports}
  host: 127.0.0.1
  port: 8000
  allow_registration: true
corpus:
  registry: {root}/corpus/documents.yaml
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
  timeout_seconds: 120
retrieval:
  top_k: 5
  candidate_k: 30
  rrf_k: 60
  min_score: 0.75
  min_similarity: 0.70
"""


@dataclass
class Browser:
    client: TestClient
    app: Any
    connection: sqlite3.Connection
    alice_id: int
    bob_id: int
    section_ids: dict[str, int]
    settings_path: Path

    def csrf(self, path: str = "/") -> str:
        response = self.client.get(path)
        assert response.status_code == 200, (path, response.status_code)
        match = re.search(
            r'name="csrf_token" value="([^"]+)"', response.text
        )
        assert match, f"no csrf token on {path}"
        return match.group(1)

    def login(self, username: str = "alice", password: str = PASSWORD) -> None:
        self.client.cookies.clear()
        page = self.client.get("/login")
        assert page.status_code == 200
        match = re.search(
            r'name="csrf_token" value="([^"]+)"', page.text
        )
        assert match
        response = self.client.post(
            "/login",
            data={
                "username": username,
                "password": password,
                "csrf_token": match.group(1),
                "next": "/",
            },
            follow_redirects=False,
        )
        assert response.status_code == 303, response.text

    def logout(self) -> None:
        token = self.csrf("/")
        response = self.client.post(
            "/logout", data={"csrf_token": token}, follow_redirects=False
        )
        assert response.status_code == 303


def _add_document(
    connection: sqlite3.Connection,
    slug: str,
    title: str,
    short_name: str,
    doc_type: str,
    year: int,
    entries: list[tuple[str, str, str, str | None, str]],
) -> None:
    connection.execute(
        """
        INSERT INTO documents
            (slug, title, short_name, doc_type, year, pdf_path, page_start, page_end)
        VALUES (?, ?, ?, ?, ?, 'test.pdf', 1, 1)
        """,
        (slug, title, short_name, doc_type, year),
    )
    document_id = int(
        connection.execute(
            "SELECT id FROM documents WHERE slug = ?", (slug,)
        ).fetchone()["id"]
    )
    for ordinal, (number, heading, body, parent, kind) in enumerate(entries):
        connection.execute(
            """
            INSERT INTO sections
                (document_id, number, heading, body, parent, ordinal, kind,
                 content_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                number,
                heading,
                body,
                parent,
                ordinal,
                kind,
                f"{slug}-{number}-hash",
            ),
        )


def _seed(connection: sqlite3.Connection) -> dict[str, int]:
    _add_document(
        connection,
        "it-act-2000",
        "The Information Technology Act, 2000",
        "IT Act",
        "act",
        2000,
        [
            (
                "43A",
                "Compensation for failure to protect data",
                "Where a body corporate is negligent in implementing reasonable "
                "security practices, it shall be liable to pay compensation.",
                "Chapter IX: PENALTIES, COMPENSATION AND ADJUDICATION",
                "section",
            ),
            (
                "66",
                "Computer related offences",
                "Whoever dishonestly or fraudulently does any act referred to in "
                "section 43 commits an offence.",
                "Chapter XI: OFFENCES",
                "section",
            ),
            (
                "66C",
                "Punishment for identity theft",
                "Whoever, dishonestly or fraudulently, makes use of the electronic "
                "signature, password or any other unique identification feature of "
                "any other person commits identity theft.",
                "Chapter XI: OFFENCES",
                "section",
            ),
            (
                "66F",
                "Punishment for cyber terrorism",
                "Whoever with intent to threaten the unity, integrity, sovereignty "
                "or security of India commits cyber terrorism.",
                "Chapter XI: OFFENCES",
                "section",
            ),
            (
                "69A",
                "Power to issue directions for blocking for public access",
                "The Central Government may direct blocking of information through "
                "any computer resource.",
                "Chapter XI: OFFENCES",
                "section",
            ),
            (
                "79",
                "Exemption from liability of intermediary in certain cases",
                "An intermediary shall not be liable for third-party information if "
                "it observes due diligence.",
                "Chapter XII: INTERMEDIARIES NOT TO BE LIABLE",
                "section",
            ),
        ],
    )
    _add_document(
        connection,
        "dpdp-act-2023",
        "The Digital Personal Data Protection Act, 2023",
        "DPDP Act",
        "act",
        2023,
        [
            (
                "4",
                "Grounds for processing personal data",
                "Personal data may be processed only for a lawful purpose after "
                "consent or for certain legitimate uses.",
                "Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
                "section",
            ),
            (
                "5",
                "Notice",
                "A Data Fiduciary shall give notice describing the personal data "
                "and the purpose of processing.",
                "Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
                "section",
            ),
            (
                "6",
                "Consent",
                "Consent shall be free, specific, informed, unconditional and "
                "unambiguous with a clear affirmative action.",
                "Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
                "section",
            ),
            (
                "8",
                "General obligations of Data Fiduciary",
                "A Data Fiduciary shall protect personal data, intimate a breach "
                "to the Board and each affected Data Principal, and redress "
                "grievances.",
                "Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
                "section",
            ),
            (
                "9",
                "Processing of personal data of children",
                "Before processing a child's personal data, verifiable consent of "
                "the parent or lawful guardian shall be obtained.",
                "Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
                "section",
            ),
            (
                "10",
                "Additional obligations of Significant Data Fiduciary",
                "A Significant Data Fiduciary shall appoint a Data Protection "
                "Officer and conduct data audits.",
                "Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
                "section",
            ),
            (
                "11",
                "Right to access information about personal data",
                "A Data Principal may obtain a summary of personal data being "
                "processed and the identities of Data Fiduciaries.",
                "Chapter III: RIGHTS AND DUTIES OF DATA PRINCIPAL",
                "section",
            ),
            (
                "13",
                "Right of grievance redressal",
                "A Data Principal may seek redressal of a grievance before the "
                "Data Fiduciary or the Board.",
                "Chapter III: RIGHTS AND DUTIES OF DATA PRINCIPAL",
                "section",
            ),
            (
                "33",
                "Penalties",
                "The Board may impose a penalty for a breach of the obligations "
                "in the Act.",
                "Chapter VIII: PENALTIES AND ADJUDICATION",
                "section",
            ),
        ],
    )
    _add_document(
        connection,
        "spdi-rules-2011",
        "The SPDI Rules, 2011",
        "SPDI Rules",
        "rules",
        2011,
        [
            (
                "5",
                "Collection of information",
                "A body corporate shall collect sensitive personal data only with "
                "prior consent and for a lawful purpose.",
                None,
                "section",
            ),
            (
                "6",
                "Disclosure of information",
                "Sensitive personal data shall not be disclosed without consent.",
                None,
                "section",
            ),
            (
                "8",
                "Reasonable Security Practices and Procedures",
                "A body corporate shall implement reasonable security practices "
                "such as an IS/ISO 27001 standard.",
                None,
                "section",
            ),
        ],
    )
    _add_document(
        connection,
        "dpdp-rules-2025",
        "The Digital Personal Data Protection Rules, 2025",
        "DPDP Rules",
        "rules",
        2025,
        [
            (
                "6",
                "Reasonable security safeguards",
                "A Data Fiduciary shall deploy technical and organisational "
                "measures to protect personal data.",
                None,
                "section",
            ),
            (
                "7",
                "Intimation of personal data breach",
                "On a personal data breach, the Data Fiduciary shall intimate each "
                "affected Data Principal without delay and the Board within 72 "
                "hours.",
                None,
                "section",
            ),
            (
                "10",
                "Verifiable consent for processing of personal data of child",
                "Verifiable consent shall be obtained from the parent or lawful "
                "guardian before processing a child's data.",
                None,
                "section",
            ),
            (
                "14",
                "Rights of Data Principals",
                "The Data Principal may exercise rights under the Act through a "
                "user account or registered communication channel.",
                None,
                "section",
            ),
            (
                "First Schedule",
                "",
                "Schedule text.",
                None,
                "schedule",
            ),
        ],
    )
    connection.commit()
    section_ids: dict[str, int] = {}
    for row in connection.execute(
        """
        SELECT d.slug, s.number, s.id
        FROM sections s JOIN documents d ON d.id = s.document_id
        """
    ):
        section_ids[f"{row['slug']}#{row['number']}"] = int(row["id"])
    return section_ids


@pytest.fixture()
def browser(tmp_path: Path) -> Browser:
    database = tmp_path / "library.db"
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        SETTINGS.format(
            database=database,
            reports=tmp_path / "reports",
            root=Path(__file__).resolve().parent.parent,
        ),
        encoding="utf-8",
    )
    app = create_app(settings_path)
    app.state.retriever = None
    app.state.retriever_error = None
    connection = app.state.connection
    section_ids = _seed(connection)
    alice_id = create_user(connection, "alice", PASSWORD)
    bob_id = create_user(connection, "bob", PASSWORD)
    client = TestClient(app)
    yield Browser(
        client=client,
        app=app,
        connection=connection,
        alice_id=alice_id,
        bob_id=bob_id,
        section_ids=section_ids,
        settings_path=settings_path,
    )
    connection.close()
