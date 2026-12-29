"""Regression tests for UI assets, multi-Enter / concurrency guards, and bug fixes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from app.answer import AnswerResult
from app.evaluation import EvaluationJob
from app.retrieval import SearchHit, SectionRecord

from conftest import Browser

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def test_register_then_logout_and_login_with_same_password(browser: Browser) -> None:
    browser.client.cookies.clear()
    token = browser.csrf("/register")
    reg = browser.client.post(
        "/register",
        data={
            "username": "freshuser",
            "password": "my-strong-password",
            "csrf_token": token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert reg.status_code == 303

    browser.logout()

    login_token = browser.csrf("/login")
    login = browser.client.post(
        "/login",
        data={
            "username": "freshuser",
            "password": "my-strong-password",
            "csrf_token": login_token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert login.status_code == 303
    assert login.headers["location"] == "/"


def test_html_error_pages_for_browser_and_json_for_api(browser: Browser) -> None:
    browser.login()

    # Non-integer section ID triggers 422 RequestValidationError -> HTML for browser
    bad_section = browser.client.get(
        "/section/not-an-int",
        headers={"Accept": "text/html"},
    )
    assert bad_section.status_code == 422
    assert "<!doctype html>" in bad_section.text.lower()
    assert "Invalid form input" in bad_section.text

    # Missing CSRF triggers 403 -> HTML for browser
    no_csrf = browser.client.post(
        "/threads/create",
        data={"title": "Missing CSRF"},
        headers={"Accept": "text/html"},
        follow_redirects=False,
    )
    assert no_csrf.status_code == 403
    assert "<!doctype html>" in no_csrf.text.lower()
    assert "Session verification failed" in no_csrf.text

    # Unknown answer save with empty new thread title -> 400 HTML
    cursor = browser.connection.execute(
        "INSERT INTO answers (user_id, question, answer, supported) VALUES (?, 'Q', 'A', 1)",
        (browser.alice_id,),
    )
    browser.connection.commit()
    answer_id = int(cursor.lastrowid)
    token = browser.csrf("/")
    bad_save = browser.client.post(
        f"/answers/{answer_id}/save",
        data={"thread_id": "new", "new_title": "   ", "csrf_token": token},
        headers={"Accept": "text/html"},
        follow_redirects=False,
    )
    assert bad_save.status_code == 400
    assert "<!doctype html>" in bad_save.text.lower()
    assert "Choose an existing thread" in bad_save.text

    # API client asking for JSON still receives JSON
    api_404 = browser.client.get(
        "/evaluation/progress/nonexistent",
        headers={"Accept": "application/json"},
    )
    assert api_404.status_code == 404
    assert api_404.json()["detail"] == "Evaluation job not found"


def test_ask_prevalidates_new_thread_title_before_llm(
    browser: Browser, monkeypatch
) -> None:
    from app import main as main_module

    browser.login()
    called = False

    def should_not_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("LLM pipeline should not run when new_title is empty")

    monkeypatch.setattr(main_module, "answer_question", should_not_run)
    browser.app.state.retriever = object()

    token = browser.csrf("/")
    response = browser.client.post(
        "/ask",
        data={
            "question": "What is identity theft?",
            "thread_id": "new",
            "new_title": "   ",
            "csrf_token": token,
        },
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert called is False
    assert "Choose an existing thread or enter a title for a new one." in response.text


def test_concurrent_thread_writes_do_not_crash_sqlite(browser: Browser) -> None:
    browser.login()
    token = browser.csrf("/threads")

    def create_one(idx: int) -> int:
        res = browser.client.post(
            "/threads/create",
            data={"title": f"Concurrent Matter {idx}", "reference": "", "csrf_token": token},
            follow_redirects=False,
        )
        return res.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        codes = list(pool.map(create_one, range(12)))

    assert all(code == 303 for code in codes)
    count = browser.connection.execute(
        "SELECT count(*) FROM threads WHERE user_id = ?", (browser.alice_id,)
    ).fetchone()[0]
    assert count == 12


def test_duplicate_full_evaluation_redirects_to_active_job(
    browser: Browser, monkeypatch
) -> None:
    from app import main as main_module

    browser.login()
    browser.app.state.retriever = object()
    monkeypatch.setattr(main_module, "check_model", lambda settings: (True, ""))
    job = EvaluationJob(
        id="active-job-1",
        user_id=browser.alice_id,
        mode="full",
        total=40,
        status="running",
    )
    browser.app.state.evaluation_jobs[job.id] = job

    token = browser.csrf("/evaluation")
    res = browser.client.post(
        "/evaluation/start",
        data={"mode": "full", "csrf_token": token},
        follow_redirects=False,
    )
    assert res.status_code == 303
    assert res.headers["location"] == "/evaluation?job=active-job-1"
    assert len(browser.app.state.evaluation_jobs) == 1


def test_ui_assets_guards_and_fixes(browser: Browser) -> None:
    browser.login()

    # Original static fabric assets exist and serve cleanly
    for path in ("/static/css/fabric.css", "/static/js/fabric.js"):
        res = browser.client.get(path)
        assert res.status_code == 200, path

    # Original fabric.js renders crystal-yellow fabric
    fabric_js = (STATIC_DIR / "js/fabric.js").read_text(encoding="utf-8")
    assert "legalFabric" in fabric_js
    assert "[255, 216, 58]" in fabric_js

    # Ask page uses form.ask, login page also uses form.ask without ask-specific fields
    ask_html = browser.client.get("/").text
    assert 'class="ask frost"' in ask_html
    assert "What this library covers" in ask_html

    # Section breadcrumb points to document page, not /library#slug
    section_id = browser.section_ids["it-act-2000#66C"]
    section_html = browser.client.get(f"/section/{section_id}").text
    assert 'href="/library/it-act-2000"' in section_html
    assert 'href="/library#it-act-2000"' not in section_html
