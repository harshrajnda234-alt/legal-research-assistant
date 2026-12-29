"""Day 4 carry-over fixes: users, session secret, registration and header."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.auth import session_secret, verify_password
from app.db import init_db
from app.main import create_app
from app.users import main as users_main

from conftest import Browser


def test_legacy_users_email_column_is_renamed(tmp_path: Path) -> None:
    database = tmp_path / "legacy.db"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE users ("
        "id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, "
        "password_hash TEXT NOT NULL, created_at TEXT DEFAULT (datetime('now')))"
    )
    connection.execute(
        "INSERT INTO users (email, password_hash) VALUES ('  Alice ', 'hash')"
    )
    connection.commit()
    connection.close()

    migrated = init_db(database)
    columns = {
        str(row["name"]) for row in migrated.execute("PRAGMA table_info(users)")
    }
    assert "username" in columns
    assert "email" not in columns
    assert migrated.execute(
        "SELECT username FROM users"
    ).fetchone()["username"] == "Alice"
    migrated.close()


def test_session_secret_file_is_created_once_with_owner_only_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LEGAL_SESSION_SECRET", raising=False)
    path = tmp_path / "data" / ".session_secret"
    first = session_secret(path)
    second = session_secret(path)
    assert first == second
    assert len(first) >= 32
    assert path.read_text(encoding="utf-8").strip() == first
    assert (path.stat().st_mode & 0o777) == 0o600


def test_login_username_is_case_insensitive(browser: Browser) -> None:
    browser.client.cookies.clear()
    page = browser.client.get("/login")
    token = page.text.split('name="csrf_token" value="', 1)[1].split('"', 1)[0]
    response = browser.client.post(
        "/login",
        data={
            "username": "  ALICE ",
            "password": "correct horse battery staple",
            "csrf_token": token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303


def test_users_cli_list_and_reset_password(
    browser: Browser, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = str(browser.settings_path)
    assert users_main(["--settings", settings, "list"]) == 0
    output = capsys.readouterr().out
    assert "alice" in output and "bob" in output

    answers = iter(["new password 1", "new password 1"])
    monkeypatch.setattr("app.users.getpass.getpass", lambda prompt="": next(answers))
    assert users_main(["--settings", settings, "reset-password", "ALICE"]) == 0
    row = browser.connection.execute(
        "SELECT username, password_hash FROM users WHERE username = 'alice'"
    ).fetchone()
    assert row is not None
    assert verify_password("new password 1", str(row["password_hash"]))


def test_registration_is_off_by_default(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        f"""\
app:
  database: {tmp_path / 'library.db'}
  reports_dir: {tmp_path / 'reports'}
  host: 127.0.0.1
  port: 8000
corpus:
  registry: {Path(__file__).resolve().parent.parent / 'corpus/documents.yaml'}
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
""",
        encoding="utf-8",
    )
    application = create_app(settings_path)
    client = TestClient(application)
    login = client.get("/login")
    assert login.status_code == 200
    assert "Create account" not in login.text
    assert client.get("/register").status_code == 404
    application.state.connection.close()


def test_section_header_does_not_repeat_the_year(browser: Browser) -> None:
    browser.login()
    section_id = browser.section_ids["it-act-2000#66C"]
    response = browser.client.get(f"/section/{section_id}")
    assert response.status_code == 200
    assert "The Information Technology Act, 2000 · 2000" not in response.text
    assert '<p class="eyebrow">The Information Technology Act, 2000</p>' in response.text
