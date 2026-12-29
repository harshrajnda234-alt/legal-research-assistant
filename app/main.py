"""FastAPI application: home question box, cited answers, and the library."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
import html
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any
from urllib.parse import quote

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.answer import (
    REFUSAL_MESSAGE,
    answer_question,
    render_answer_html,
    warm_model,
)
from app.brain import SmallBrain
from app.auth import (
    SESSION_COOKIE,
    SESSION_TTL_SECONDS,
    create_session,
    hash_password,
    load_user,
    production_mode,
    read_session,
    safe_next,
    session_secret,
    verify_csrf,
    verify_password,
)
from app.db import connect, init_db
from app.evaluation import (
    EvaluationJob,
    check_model,
    compare_runs,
    full_metrics,
    list_runs,
    load_gold,
    load_shipped_results,
    retrieval_metrics,
    retrieval_rankings,
    run_full,
    save_run,
    settings_snapshot,
)
from app.users import create_user
from app.library import (
    SEARCH_MODES,
    citation_label,
    document_tree,
    get_document,
    resolve_section,
    search_sections,
)
from app.retrieval import Retriever
from app.settings import AppSettings, load_settings
from app.threads import (
    create_thread,
    delete_thread,
    get_thread,
    list_pins,
    list_threads,
    pin_section,
    pinned_keys,
    rename_thread,
    save_answer_to_thread,
    thread_messages,
    unpin_section,
    update_notes,
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"
APP_VERSION = (
    VERSION_FILE.read_text(encoding="utf-8").strip()
    if VERSION_FILE.is_file()
    else "1.1.0"
)

MAX_QUESTION_CHARS = 1000
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_SECONDS = 300


def legal_paragraphs(text: str) -> Markup:
    """Escape statutory text and add readable paragraph breaks."""
    escaped = html.escape(text)
    escaped = re.sub(
        r"(?<=[.;:])\s+(?=\(\d+[A-Za-z]?\)\s)", "\n\n", escaped
    )
    escaped = re.sub(
        r"(?<=[.;:])\s+(?=Provided (?:further )?that\b)", "\n\n", escaped
    )
    paragraphs = [part.strip() for part in escaped.split("\n\n") if part.strip()]
    return Markup("".join(f"<p>{part}</p>" for part in paragraphs))


def _corpus_overview(connection: sqlite3.Connection) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = connection.execute(
        """
        SELECT d.id, d.slug, d.title, d.short_name, d.doc_type, d.year,
               d.source_url, d.source_note,
               (SELECT count(*) FROM sections s
                WHERE s.document_id = d.id AND s.kind = 'section') AS section_count,
               (SELECT count(*) FROM sections s
                WHERE s.document_id = d.id AND s.kind = 'schedule') AS schedule_count
        FROM documents d
        ORDER BY d.id
        """
    ).fetchall()
    documents = [dict(row) for row in rows]
    totals = {
        "documents": len(documents),
        "sections": sum(document["section_count"] for document in documents),
        "schedules": sum(document["schedule_count"] for document in documents),
        "chunks": int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0]),
    }
    return documents, totals


def _kind_label(section: dict[str, Any]) -> str:
    if section["kind"] == "schedule":
        return str(section["number"])
    if section["doc_type"] == "rules":
        return f"Rule {section['number']}"
    return f"Section {section['number']}"


def create_app(settings_path: Path | str | None = None) -> FastAPI:
    configured = settings_path or os.environ.get("LEGAL_SETTINGS", "settings.yaml")
    settings = load_settings(configured)
    connection = init_db(settings.database)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.model_warm_error = None
        application.state.brain = None
        try:
            chunk_count = int(
                connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
            )
            if chunk_count:
                application.state.retriever = Retriever(connection, settings)
                application.state.brain = SmallBrain(
                    connection, application.state.retriever, settings
                )
            else:
                application.state.retriever = None
            application.state.retriever_error = None
        except Exception as error:  # missing model/cache should not hide the library
            application.state.retriever = None
            application.state.brain = None
            application.state.retriever_error = str(error)

        if (
            application.state.retriever is not None
            and os.environ.get("LEGAL_WARM_MODEL", "1") != "0"
        ):
            def warm() -> None:
                application.state.model_warm_error = warm_model(settings)

            threading.Thread(target=warm, daemon=True).start()
        yield
        connection.close()

    application = FastAPI(title="IT & Data Law Library", lifespan=lifespan)
    application.state.settings = settings
    application.state.connection = connection
    application.state.brain = None
    application.state.answer_lock = threading.Lock()
    application.state.evaluation_jobs = {}
    application.state.evaluation_lock = threading.Lock()
    application.state.login_failures = {}
    application.state.login_lock = threading.Lock()
    secret = session_secret(settings.database.parent / ".session_secret")
    application.state.session_secret = secret

    def template_context(request: Request) -> dict[str, Any]:
        return {
            "current_user": getattr(request.state, "user", None),
            "csrf_token": getattr(request.state, "csrf_token", ""),
            "registration_enabled": settings.allow_registration,
        }

    templates = Jinja2Templates(
        directory=str(TEMPLATES_DIR), context_processors=[template_context]
    )
    templates.env.filters["legal_paragraphs"] = legal_paragraphs

    def _wants_json(request: Request) -> bool:
        path = request.url.path
        if path == "/healthz" or path.startswith("/evaluation/progress/"):
            return True
        accept = request.headers.get("accept", "")
        return "application/json" in accept and "text/html" not in accept

    def _error_title(status_code: int) -> str:
        titles = {
            400: "Invalid request",
            403: "Session verification failed",
            404: "Not found",
            422: "Invalid form input",
            429: "Too many requests",
            500: "Unexpected server error",
            503: "Service unavailable",
        }
        return titles.get(status_code, "Request could not be completed")

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> Any:
        if _wants_json(request):
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        if exc.status_code == 404:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": str(exc.detail or "That page was not found.")},
                status_code=404,
            )
        detail = str(exc.detail or "The request could not be completed.")
        if exc.status_code == 403 and "CSRF" in detail:
            detail = "Your form session expired or could not be verified. Reload the page and try again."
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "status_code": exc.status_code,
                "title": _error_title(exc.status_code),
                "message": detail,
            },
            status_code=exc.status_code,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> Any:
        if _wants_json(request):
            return JSONResponse({"detail": exc.errors()}, status_code=422)
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "status_code": 422,
                "title": "Invalid form input",
                "message": "One or more submitted fields were missing or in an unexpected format.",
            },
            status_code=422,
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> Any:
        if _wants_json(request):
            return JSONResponse(
                {"detail": "Internal server error"}, status_code=500
            )
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "status_code": 500,
                "title": "Unexpected server error",
                "message": "An unexpected error occurred while processing your request. Please try again.",
            },
            status_code=500,
        )

    application.mount(
        "/static", StaticFiles(directory=str(STATIC_DIR)), name="static"
    )

    def set_session_cookie(response: Any, token: str) -> None:
        response.set_cookie(
            SESSION_COOKIE,
            token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=production_mode(),
            path="/",
        )

    def _login_key(request: Request, username: str) -> tuple[str, str]:
        host = request.client.host if request.client else "unknown"
        return host, username.strip().casefold()

    def _recent_failures(key: tuple[str, str]) -> list[float]:
        now = time.monotonic()
        with application.state.login_lock:
            stamps = [
                stamp
                for stamp in application.state.login_failures.get(key, [])
                if now - stamp < LOGIN_WINDOW_SECONDS
            ]
            if stamps:
                application.state.login_failures[key] = stamps
            else:
                application.state.login_failures.pop(key, None)
            return stamps

    def _record_login_failure(key: tuple[str, str]) -> None:
        with application.state.login_lock:
            application.state.login_failures.setdefault(key, []).append(
                time.monotonic()
            )

    def _clear_login_failures(key: tuple[str, str]) -> None:
        with application.state.login_lock:
            application.state.login_failures.pop(key, None)

    @application.middleware("http")
    async def require_login(request: Request, call_next: Any) -> Any:
        session = read_session(secret, request.cookies.get(SESSION_COOKIE, ""))
        user = load_user(connection, session.user_id) if session else None
        request.state.session = session
        request.state.user = None if user is None else dict(user)
        request.state.csrf_token = session.csrf if session else ""

        path = request.url.path
        if path.startswith("/static/"):
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
            return response
        if (
            path in ("/login", "/register", "/healthz")
            or path == "/favicon.ico"
        ):
            return await call_next(request)
        if request.state.user is None:
            target = path
            if request.url.query:
                target = f"{target}?{request.url.query}"
            return RedirectResponse(f"/login?next={quote(target)}", status_code=303)
        return await call_next(request)

    @application.get("/healthz")
    def healthz() -> JSONResponse:
        """Unauthenticated liveness/readiness probe used by install tests."""
        try:
            documents, totals = _corpus_overview(connection)
            ready = totals["chunks"] > 0
            return JSONResponse(
                {
                    "status": "ok" if ready else "empty",
                    "version": APP_VERSION,
                    "corpus_ready": ready,
                    "documents": totals["documents"],
                    "sections": totals["sections"],
                    "schedules": totals["schedules"],
                    "chunks": totals["chunks"],
                },
                status_code=200 if ready else 503,
            )
        except sqlite3.Error as error:
            return JSONResponse(
                {
                    "status": "error",
                    "version": APP_VERSION,
                    "corpus_ready": False,
                    "error": str(error),
                },
                status_code=503,
            )

    @application.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "/") -> Any:
        session = getattr(request.state, "session", None)
        if session is not None and session.user_id is not None:
            return RedirectResponse(safe_next(next), status_code=303)
        if session is None:
            token, session = create_session(secret, None)
            request.state.session = session
            request.state.csrf_token = session.csrf
            response = templates.TemplateResponse(
                request, "login.html", {"next": safe_next(next), "error": None}
            )
            set_session_cookie(response, token)
            return response
        return templates.TemplateResponse(
            request, "login.html", {"next": safe_next(next), "error": None}
        )

    @application.post("/login", response_class=HTMLResponse)
    async def login_submit(
        request: Request,
        username: str = Form(""),
        password: str = Form(""),
        next: str = Form("/"),
        _: None = Depends(verify_csrf),
    ) -> Any:
        key = _login_key(request, username)
        if len(_recent_failures(key)) >= LOGIN_MAX_FAILURES:
            return templates.TemplateResponse(
                request,
                "login.html",
                {
                    "next": safe_next(next),
                    "error": (
                        "Too many failed sign-in attempts. "
                        "Wait a few minutes and try again."
                    ),
                },
                status_code=429,
            )
        user = connection.execute(
            "SELECT id, username, password_hash FROM users "
            "WHERE username = ? COLLATE NOCASE",
            (username.strip(),),
        ).fetchone()
        if user is None or not verify_password(password, str(user["password_hash"])):
            _record_login_failure(key)
            return templates.TemplateResponse(
                request,
                "login.html",
                {
                    "next": safe_next(next),
                    "error": "Invalid username or password.",
                },
                status_code=401,
            )
        _clear_login_failures(key)
        token, _session = create_session(secret, int(user["id"]))
        response = RedirectResponse(safe_next(next), status_code=303)
        set_session_cookie(response, token)
        return response

    @application.get("/register", response_class=HTMLResponse)
    def register_page(request: Request, next: str = "/") -> Any:
        if not settings.allow_registration:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "Account creation is disabled by the administrator."},
                status_code=404,
            )
        session = getattr(request.state, "session", None)
        if session is not None and session.user_id is not None:
            return RedirectResponse(safe_next(next), status_code=303)
        if session is None:
            token, session = create_session(secret, None)
            request.state.session = session
            request.state.csrf_token = session.csrf
            response = templates.TemplateResponse(
                request, "register.html", {"next": safe_next(next), "error": None}
            )
            set_session_cookie(response, token)
            return response
        return templates.TemplateResponse(
            request, "register.html", {"next": safe_next(next), "error": None}
        )

    @application.post("/register", response_class=HTMLResponse)
    async def register_submit(
        request: Request,
        username: str = Form(""),
        password: str = Form(""),
        next: str = Form("/"),
        _: None = Depends(verify_csrf),
    ) -> Any:
        if not settings.allow_registration:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "Account creation is disabled by the administrator."},
                status_code=404,
            )
        username = username.strip()
        if not username:
            return templates.TemplateResponse(
                request,
                "register.html",
                {"next": safe_next(next), "error": "Enter a username."},
                status_code=400,
            )
        if len(password) < 8:
            return templates.TemplateResponse(
                request,
                "register.html",
                {
                    "next": safe_next(next),
                    "error": "Password must be at least 8 characters.",
                },
                status_code=400,
            )
        try:
            user_id = create_user(connection, username, password)
        except ValueError as error:
            return templates.TemplateResponse(
                request,
                "register.html",
                {"next": safe_next(next), "error": str(error)},
                status_code=409,
            )
        token, _session = create_session(secret, int(user_id))
        response = RedirectResponse(safe_next(next), status_code=303)
        set_session_cookie(response, token)
        return response

    @application.post("/logout")
    def logout(_: None = Depends(verify_csrf)) -> Any:
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    def _selected_thread(
        connection: sqlite3.Connection,
        user_id: int,
        thread_id: str,
        new_title: str,
        new_reference: str,
    ) -> int | None:
        if thread_id == "new":
            if not new_title.strip():
                return None
            return create_thread(connection, user_id, new_title, new_reference)
        try:
            candidate = int(thread_id)
        except ValueError:
            return None
        return (
            candidate
            if get_thread(connection, candidate, user_id) is not None
            else None
        )

    def index_context(
        question: str = "",
        result: Any = None,
        rendered_answer: str | None = None,
        form_error: str | None = None,
        page: str = "ask",
        user_id: int | None = None,
        answer_mode: str = "fast",
    ) -> dict[str, Any]:
        documents, totals = _corpus_overview(connection)
        setup_message = None
        if application.state.retriever is None:
            if totals["chunks"] == 0:
                setup_message = (
                    "The corpus is empty. Run <code>python -m app.ingest</code>, "
                    "then restart the server."
                )
            elif getattr(application.state, "retriever_error", None):
                setup_message = (
                    "Retrieval could not start: "
                    f"<code>{html.escape(application.state.retriever_error)}</code>"
                )
        brain = getattr(application.state, "brain", None)
        return {
            "documents": documents,
            "totals": totals,
            "question": question,
            "result": result,
            "rendered_answer": rendered_answer,
            "refusal_message": REFUSAL_MESSAGE,
            "form_error": form_error,
            "setup_message": setup_message,
            "threads": list_threads(connection, user_id) if user_id else [],
            "answer_mode": answer_mode if answer_mode in ("fast", "llm") else "fast",
            "brain_stats": brain.stats if brain is not None else None,
            "llm_model": settings.llm.model,
            "page": page,
        }

    def _valid_thread_choice(
        user_id: int, thread_id: str, new_title: str
    ) -> bool:
        if not thread_id:
            return True
        if thread_id == "new":
            return bool(new_title.strip())
        try:
            candidate = int(thread_id)
        except ValueError:
            return False
        return get_thread(connection, candidate, user_id) is not None

    def _validate_question_text(
        request: Request,
        question: str,
        user_id: int,
        answer_mode: str = "fast",
    ) -> HTMLResponse | None:
        if len(question) > MAX_QUESTION_CHARS:
            return templates.TemplateResponse(
                request,
                "index.html",
                index_context(
                    question=question[:MAX_QUESTION_CHARS],
                    form_error=(
                        f"Keep the question to {MAX_QUESTION_CHARS} characters "
                        "or fewer."
                    ),
                    page="ask",
                    user_id=user_id,
                    answer_mode=answer_mode,
                ),
                status_code=400,
            )
        if CONTROL_CHARS.search(question):
            return templates.TemplateResponse(
                request,
                "index.html",
                index_context(
                    form_error="Remove control characters from the question.",
                    page="ask",
                    user_id=user_id,
                    answer_mode=answer_mode,
                ),
                status_code=400,
            )
        return None

    def _run_answer(
        request: Request,
        question: str,
        user_id: int,
        answer_mode: str = "fast",
    ) -> tuple[Any | None, HTMLResponse | None]:
        mode = answer_mode if answer_mode in ("fast", "llm") else "fast"
        if application.state.retriever is None:
            return None, templates.TemplateResponse(
                request,
                "index.html",
                index_context(
                    question=question,
                    form_error="The corpus or retrieval model is not ready; see the setup note.",
                    page="ask",
                    user_id=user_id,
                    answer_mode=mode,
                ),
                status_code=503,
            )
        try:
            with application.state.answer_lock:
                result = answer_question(
                    question,
                    application.state.retriever,
                    settings,
                    connection,
                    user_id=user_id,
                    brain=getattr(application.state, "brain", None),
                    answer_mode=mode,
                )
            return result, None
        except Exception as error:  # unexpected error should not expose internals
            form_error = (
                "The assistant could not answer right now. "
                f"<code>{html.escape(str(error))}</code>"
            )
            return None, templates.TemplateResponse(
                request,
                "index.html",
                index_context(
                    question=question,
                    form_error=form_error,
                    page="ask",
                    user_id=user_id,
                    answer_mode=mode,
                ),
                status_code=500,
            )

    @application.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        question = request.query_params.get("q", "").strip()
        mode = request.query_params.get("mode", "fast").strip()
        answer_mode = mode if mode in ("fast", "llm") else "fast"
        result = None
        rendered_answer = None
        if question:
            invalid = _validate_question_text(request, question, user_id, answer_mode)
            if invalid is not None:
                return invalid
            result, error_response = _run_answer(
                request, question, user_id, answer_mode=answer_mode
            )
            if error_response is not None:
                return error_response
            rendered_answer = (
                render_answer_html(result.answer, result.citations)
                if result.supported
                else None
            )
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                **index_context(
                    question=question,
                    page="ask",
                    user_id=user_id,
                    answer_mode=answer_mode,
                ),
                "result": result,
                "rendered_answer": rendered_answer,
            },
        )

    @application.post("/ask", response_class=HTMLResponse)
    def ask(
        request: Request,
        question: str = Form(""),
        thread_id: str = Form(""),
        new_title: str = Form(""),
        new_reference: str = Form(""),
        answer_mode: str = Form("fast"),
        _: None = Depends(verify_csrf),
    ) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        mode = answer_mode if answer_mode in ("fast", "llm") else "fast"
        question = question.strip()
        if not question:
            return templates.TemplateResponse(
                request,
                "index.html",
                index_context(
                    form_error="Enter a question to search the library.",
                    page="ask",
                    user_id=user_id,
                    answer_mode=mode,
                ),
                status_code=400,
            )
        invalid = _validate_question_text(request, question, user_id, mode)
        if invalid is not None:
            return invalid
        if not _valid_thread_choice(user_id, thread_id, new_title):
            return templates.TemplateResponse(
                request,
                "index.html",
                index_context(
                    question=question,
                    form_error="Choose an existing thread or enter a title for a new one.",
                    page="ask",
                    user_id=user_id,
                    answer_mode=mode,
                ),
                status_code=400,
            )

        result, error_response = _run_answer(
            request, question, user_id, answer_mode=mode
        )
        if error_response is not None:
            return error_response

        if thread_id:
            target = _selected_thread(
                connection,
                user_id,
                thread_id,
                new_title,
                new_reference,
            )
            if target is not None and result.answer_id is not None:
                save_answer_to_thread(
                    connection, result.answer_id, target, user_id
                )
                return RedirectResponse(f"/threads/{target}", status_code=303)
            form_error = "Choose an existing thread or enter a title for a new one."
        else:
            form_error = None

        rendered = (
            render_answer_html(result.answer, result.citations)
            if result.supported
            else None
        )
        return templates.TemplateResponse(
            request,
            "index.html",
            index_context(
                question=question,
                result=result,
                rendered_answer=rendered,
                form_error=form_error,
                page="ask",
                user_id=user_id,
                answer_mode=mode,
            ),
        )

    @application.get("/library", response_class=HTMLResponse)
    def library(
        request: Request,
        q: str = "",
        mode: str = "text",
        doc: str = "",
    ) -> HTMLResponse:
        documents, totals = _corpus_overview(connection)
        query = q.strip()
        selected_mode = mode if mode in SEARCH_MODES else "text"
        selected_doc = doc.strip()
        results = (
            search_sections(
                connection, query, selected_mode, selected_doc or None
            )
            if query
            else []
        )
        user_id = int(request.state.user["id"])
        return templates.TemplateResponse(
            request,
            "library.html",
            {
                "documents": documents,
                "totals": totals,
                "query": query,
                "mode": selected_mode,
                "selected_doc": selected_doc,
                "results": results,
                "threads": list_threads(connection, user_id),
                "page": "library",
            },
        )

    @application.get("/library/{document_slug}/jump", response_class=HTMLResponse)
    def library_jump(
        request: Request, document_slug: str, number: str = ""
    ) -> HTMLResponse:
        document = get_document(connection, document_slug)
        if document is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That document is not in the library."},
                status_code=404,
            )
        section = resolve_section(connection, int(document["id"]), number)
        if section is not None:
            return RedirectResponse(f"/section/{section['id']}", status_code=303)
        return templates.TemplateResponse(
            request,
            "library_document.html",
            {
                "document": document,
                "groups": document_tree(connection, int(document["id"])),
                "jump_number": number,
                "jump_error": f"No section {number!r} found in {document['short_name']}.",
                "page": "library",
            },
            status_code=404,
        )

    @application.get("/library/{document_slug}", response_class=HTMLResponse)
    def library_document(request: Request, document_slug: str) -> HTMLResponse:
        document = get_document(connection, document_slug)
        if document is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That document is not in the library."},
                status_code=404,
            )
        return templates.TemplateResponse(
            request,
            "library_document.html",
            {
                "document": document,
                "groups": document_tree(connection, int(document["id"])),
                "jump_number": "",
                "jump_error": None,
                "page": "library",
            },
        )

    @application.get("/section/{section_id}", response_class=HTMLResponse)
    def section_page(request: Request, section_id: int) -> HTMLResponse:
        row = connection.execute(
            """
            SELECT s.id, s.document_id, s.number, s.heading, s.body, s.parent,
                   s.kind, s.ordinal,
                   d.slug AS document_slug, d.title AS document_title,
                   d.short_name, d.doc_type, d.year, d.source_url, d.source_note
            FROM sections s
            JOIN documents d ON d.id = s.document_id
            WHERE s.id = ?
            """,
            (section_id,),
        ).fetchone()
        if row is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That provision is not in the library."},
                status_code=404,
            )
        section = dict(row)
        previous = connection.execute(
            """
            SELECT id, number, heading, kind FROM sections
            WHERE document_id = ?
              AND (ordinal < ? OR (ordinal = ? AND id < ?))
            ORDER BY ordinal DESC, id DESC LIMIT 1
            """,
            (
                section["document_id"],
                section["ordinal"],
                section["ordinal"],
                section["id"],
            ),
        ).fetchone()
        following = connection.execute(
            """
            SELECT id, number, heading, kind FROM sections
            WHERE document_id = ?
              AND (ordinal > ? OR (ordinal = ? AND id > ?))
            ORDER BY ordinal, id LIMIT 1
            """,
            (
                section["document_id"],
                section["ordinal"],
                section["ordinal"],
                section["id"],
            ),
        ).fetchone()
        context = {
            "section": section,
            "kind_label": _kind_label(section),
            "citation": citation_label(section),
            "previous": None if previous is None else dict(previous),
            "next": None if following is None else dict(following),
            "threads": list_threads(
                connection, int(request.state.user["id"])
            ),
            "page": "section",
        }
        return templates.TemplateResponse(request, "section.html", context)

    @application.get("/threads", response_class=HTMLResponse)
    def threads_page(
        request: Request, form_error: str | None = None
    ) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        return templates.TemplateResponse(
            request,
            "threads.html",
            {
                "threads": list_threads(connection, user_id),
                "form_error": form_error,
                "page": "threads",
            },
        )

    @application.post("/threads/create", response_class=HTMLResponse)
    def thread_create(
        request: Request,
        title: str = Form(""),
        reference: str = Form(""),
        _: None = Depends(verify_csrf),
    ) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        try:
            thread_id = create_thread(connection, user_id, title, reference)
        except ValueError:
            return templates.TemplateResponse(
                request,
                "threads.html",
                {
                    "threads": list_threads(connection, user_id),
                    "form_error": "Enter a title for the thread.",
                    "page": "threads",
                },
                status_code=400,
            )
        return RedirectResponse(f"/threads/{thread_id}", status_code=303)

    def render_thread(
        request: Request, thread_id: int, form_error: str | None = None
    ) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        thread = get_thread(connection, thread_id, user_id)
        if thread is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That research thread is not in your account."},
                status_code=404,
            )
        return templates.TemplateResponse(
            request,
            "thread.html",
            {
                "thread": thread,
                "messages": thread_messages(connection, thread_id),
                "pins": list_pins(connection, thread_id),
                "pinned": {
                    f"{short_name}|{number}"
                    for short_name, number in pinned_keys(connection, thread_id)
                },
                "form_error": form_error,
                "page": "threads",
            },
        )

    @application.get("/threads/{thread_id}", response_class=HTMLResponse)
    def thread_page(request: Request, thread_id: int) -> HTMLResponse:
        return render_thread(request, thread_id)

    @application.get("/threads/{thread_id}/note", response_class=HTMLResponse)
    def thread_note(request: Request, thread_id: int) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        thread = get_thread(connection, thread_id, user_id)
        if thread is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That research thread is not in your account."},
                status_code=404,
            )
        messages = thread_messages(connection, thread_id)
        pins = list_pins(connection, thread_id)
        provisions: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for message in messages:
            for citation in message["citations"]:
                section = citation["section"]
                if section is None:
                    continue
                key = (str(section["short_name"]), str(section["number"]))
                if key in seen:
                    continue
                seen.add(key)
                provisions.append(
                    {
                        "label": citation_label(section),
                        "section": section,
                    }
                )
        for pin in pins:
            section = pin["section"]
            if section is None:
                continue
            key = (str(section["short_name"]), str(section["number"]))
            if key in seen:
                continue
            seen.add(key)
            provisions.append(
                {"label": citation_label(section), "section": section}
            )
        prepared = date.today()
        return templates.TemplateResponse(
            request,
            "thread_note.html",
            {
                "thread": thread,
                "messages": messages,
                "pins": pins,
                "provisions": provisions,
                "refusal_message": REFUSAL_MESSAGE,
                "prepared_on": f"{prepared.day} {prepared:%B %Y}",
            },
        )

    @application.post("/threads/{thread_id}/rename", response_class=HTMLResponse)
    def thread_rename(
        request: Request,
        thread_id: int,
        title: str = Form(""),
        reference: str = Form(""),
        _: None = Depends(verify_csrf),
    ) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        try:
            renamed = rename_thread(
                connection, thread_id, user_id, title, reference
            )
        except ValueError:
            return render_thread(
                request, thread_id, form_error="Enter a title for the thread."
            )
        if not renamed:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That research thread is not in your account."},
                status_code=404,
            )
        return RedirectResponse(f"/threads/{thread_id}", status_code=303)

    @application.post("/threads/{thread_id}/notes", response_class=HTMLResponse)
    def thread_notes(
        request: Request,
        thread_id: int,
        notes: str = Form(""),
        _: None = Depends(verify_csrf),
    ) -> HTMLResponse:
        user_id = int(request.state.user["id"])
        if not update_notes(connection, thread_id, user_id, notes):
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That research thread is not in your account."},
                status_code=404,
            )
        return RedirectResponse(f"/threads/{thread_id}", status_code=303)

    @application.get("/threads/{thread_id}/delete", response_class=HTMLResponse)
    def thread_delete_confirm(
        request: Request, thread_id: int
    ) -> HTMLResponse:
        thread = get_thread(
            connection, thread_id, int(request.state.user["id"])
        )
        if thread is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That research thread is not in your account."},
                status_code=404,
            )
        return templates.TemplateResponse(
            request,
            "thread_delete.html",
            {"thread": thread, "page": "threads"},
        )

    @application.post("/threads/{thread_id}/delete")
    def thread_delete(
        request: Request,
        thread_id: int,
        _: None = Depends(verify_csrf),
    ) -> RedirectResponse:
        if not delete_thread(connection, thread_id, int(request.state.user["id"])):
            raise HTTPException(status_code=404, detail="Thread not found")
        return RedirectResponse("/threads", status_code=303)

    @application.post("/threads/{thread_id}/pin")
    def thread_pin(
        request: Request,
        thread_id: int,
        section_id: int = Form(...),
        note: str = Form(""),
        _: None = Depends(verify_csrf),
    ) -> RedirectResponse:
        created = pin_section(
            connection,
            thread_id,
            int(request.state.user["id"]),
            section_id,
            note,
        )
        if created is None:
            raise HTTPException(
                status_code=404, detail="Thread or section not found."
            )
        return RedirectResponse(f"/threads/{thread_id}", status_code=303)

    @application.post("/threads/{thread_id}/unpin/{pin_id}")
    def thread_unpin(
        request: Request,
        thread_id: int,
        pin_id: int,
        _: None = Depends(verify_csrf),
    ) -> RedirectResponse:
        unpin_section(
            connection,
            thread_id,
            int(request.state.user["id"]),
            pin_id,
        )
        return RedirectResponse(f"/threads/{thread_id}", status_code=303)

    @application.post("/pin")
    def pin_from_anywhere(
        request: Request,
        thread_id: int = Form(...),
        section_id: int = Form(...),
        note: str = Form(""),
        return_to: str = Form(""),
        _: None = Depends(verify_csrf),
    ) -> RedirectResponse:
        created = pin_section(
            connection,
            thread_id,
            int(request.state.user["id"]),
            section_id,
            note,
        )
        if created is None:
            return RedirectResponse("/library", status_code=303)
        target = safe_next(return_to, f"/threads/{thread_id}")
        return RedirectResponse(target, status_code=303)

    @application.post("/answers/{answer_id}/save")
    def save_answer(
        request: Request,
        answer_id: int,
        thread_id: str = Form(""),
        new_title: str = Form(""),
        new_reference: str = Form(""),
        _: None = Depends(verify_csrf),
    ) -> RedirectResponse:
        user_id = int(request.state.user["id"])
        owned = connection.execute(
            "SELECT 1 FROM answers WHERE id = ? AND user_id = ?",
            (answer_id, user_id),
        ).fetchone()
        if owned is None:
            raise HTTPException(status_code=404, detail="Answer not found")
        target = _selected_thread(
            connection, user_id, thread_id, new_title, new_reference
        )
        if target is None or not save_answer_to_thread(
            connection, answer_id, target, user_id
        ):
            raise HTTPException(
                status_code=400,
                detail="Choose an existing thread or enter a title for a new one.",
            )
        return RedirectResponse(f"/threads/{target}", status_code=303)

    def evaluation_context(
        request: Request,
        run_id: int | None = None,
        job_id: str = "",
        failures_only: bool = False,
        error: str | None = None,
    ) -> dict[str, Any]:
        user_id = int(request.state.user["id"])
        try:
            gold = load_gold()
            gold_error = None
        except ValueError as load_error:
            gold = []
            gold_error = str(load_error)
        runs = list_runs(connection, user_id)
        selected = None
        if run_id is not None:
            selected = next((run for run in runs if int(run["id"]) == run_id), None)
            if selected is None:
                raise HTTPException(status_code=404, detail="Evaluation run not found")
        elif runs:
            selected = runs[0]
        latest = runs[0] if runs else None
        previous = next(
            (
                run
                for run in runs[1:]
                if latest is not None and run["mode"] == latest["mode"]
            ),
            None,
        )
        job = application.state.evaluation_jobs.get(job_id) if job_id else None
        if job is not None and job.user_id != user_id:
            job = None
        results = list(selected["results"]) if selected else []
        if failures_only and selected is not None and selected["mode"] == "full":
            results = [result for result in results if not result.get("correct")]
        shipped = load_shipped_results()
        return {
            "gold_count": len(gold),
            "in_scope_count": sum(1 for question in gold if question.in_scope),
            "out_scope_count": sum(1 for question in gold if not question.in_scope),
            "gold_error": gold_error,
            "runs": runs,
            "selected": selected,
            "shipped": shipped,
            "results": results,
            "latest": latest,
            "comparison": compare_runs(latest, previous),
            "job": job,
            "job_id": job_id,
            "failures_only": failures_only,
            "model_error": error,
            "page": "evaluation",
        }

    def render_evaluation(
        request: Request,
        *,
        run_id: int | None = None,
        job_id: str = "",
        failures_only: bool = False,
        error: str | None = None,
        status_code: int = 200,
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "evaluation.html",
            evaluation_context(
                request,
                run_id=run_id,
                job_id=job_id,
                failures_only=failures_only,
                error=error,
            ),
            status_code=status_code,
        )

    @application.get("/evaluation", response_class=HTMLResponse)
    def evaluation_page(
        request: Request,
        run: str = "",
        job: str = "",
        failures: int = 0,
    ) -> HTMLResponse:
        run_id = int(run) if run.isdigit() else None
        return render_evaluation(
            request,
            run_id=run_id,
            job_id=job,
            failures_only=bool(failures),
        )

    def _run_full_job(
        job: EvaluationJob, questions: list[Any]
    ) -> None:
        assert job.user_id is not None

        def progress(index: int, question: str) -> None:
            with application.state.evaluation_lock:
                job.completed = index - 1
                job.current_question = question

        def answer(question: str) -> Any:
            with application.state.answer_lock:
                result = answer_question(
                    question,
                    application.state.retriever,
                    settings,
                    connection,
                    user_id=job.user_id,
                    brain=getattr(application.state, "brain", None),
                    answer_mode="llm",
                )
            with application.state.evaluation_lock:
                job.completed += 1
            return result

        status = "failed"
        results: list[Any] = []
        try:
            results, status = run_full(
                questions,
                answer,
                on_progress=progress,
                should_cancel=job.cancel_event.is_set,
            )
        except Exception as error:  # background job must record, not crash the app
            with application.state.evaluation_lock:
                job.error = str(error)
        metrics = full_metrics(questions, results)
        run_id = None
        try:
            run_id = save_run(
                connection,
                user_id=job.user_id,
                mode="full",
                model=settings.llm.model,
                settings=settings_snapshot(settings),
                metrics=metrics,
                results=results,
                total=len(questions),
                completed=len(results),
                status=status,
            )
        except sqlite3.Error as error:
            with application.state.evaluation_lock:
                job.error = f"could not save evaluation run: {error}"
            status = "failed"
        with application.state.evaluation_lock:
            job.results = results
            job.status = status
            job.run_id = run_id
            job.finished_at = time.monotonic()
            finished_ids = [
                jid
                for jid, entry in application.state.evaluation_jobs.items()
                if entry.status != "running"
            ]
            for stale_id in finished_ids[:-20]:
                application.state.evaluation_jobs.pop(stale_id, None)

    @application.post("/evaluation/start")
    def start_evaluation(
        request: Request,
        mode: str = Form("retrieval"),
        _: None = Depends(verify_csrf),
    ) -> Any:
        user_id = int(request.state.user["id"])
        try:
            questions = load_gold()
        except ValueError as error:
            return render_evaluation(request, error=str(error), status_code=400)
        if application.state.retriever is None:
            return render_evaluation(
                request,
                error="Retrieval is not ready; build the corpus and restart the app.",
                status_code=503,
            )
        if mode == "retrieval":
            in_scope = [question for question in questions if question.in_scope]
            rankings: dict[str, dict[str, list[int]]] = {}
            result_rows: list[dict[str, Any]] = []
            for question in in_scope:
                rankings[question.id] = retrieval_rankings(
                    application.state.retriever, question.question
                )
                hybrid = rankings[question.id]["hybrid"][:5]
                result_rows.append(
                    {
                        "question_id": question.id,
                        "question": question.question,
                        "expected": list(question.expected),
                        "retrieved": [
                            {
                                "doc": application.state.retriever.sections[section_id].document_slug,
                                "section": application.state.retriever.sections[section_id].number,
                                "label": application.state.retriever.sections[section_id].label,
                            }
                            for section_id in hybrid
                        ],
                    }
                )
            metrics = retrieval_metrics(
                application.state.retriever, questions, rankings
            )
            run_id = save_run(
                connection,
                user_id=user_id,
                mode="retrieval",
                model=settings.embeddings.model,
                settings=settings_snapshot(settings),
                metrics=metrics,
                results=result_rows,
                total=len(in_scope),
                completed=len(in_scope),
                status="completed",
            )
            return RedirectResponse(f"/evaluation?run={run_id}", status_code=303)

        if mode != "full":
            return render_evaluation(
                request, error="Unknown evaluation mode.", status_code=400
            )
        reachable, message = check_model(settings)
        if not reachable:
            return render_evaluation(request, error=message, status_code=503)
        with application.state.evaluation_lock:
            existing = next(
                (
                    active
                    for active in application.state.evaluation_jobs.values()
                    if active.user_id == user_id
                    and active.mode == "full"
                    and active.status == "running"
                ),
                None,
            )
            if existing is not None:
                return RedirectResponse(
                    f"/evaluation?job={existing.id}", status_code=303
                )
            job = EvaluationJob(
                id=secrets.token_urlsafe(8),
                user_id=user_id,
                mode="full",
                total=len(questions),
            )
            application.state.evaluation_jobs[job.id] = job
        threading.Thread(
            target=_run_full_job,
            args=(job, questions),
            daemon=True,
        ).start()
        return RedirectResponse(f"/evaluation?job={job.id}", status_code=303)

    @application.get("/evaluation/progress/{job_id}")
    def evaluation_progress(request: Request, job_id: str) -> JSONResponse:
        with application.state.evaluation_lock:
            job = application.state.evaluation_jobs.get(job_id)
            if job is None or job.user_id != int(request.state.user["id"]):
                raise HTTPException(status_code=404, detail="Evaluation job not found")
            payload = {
                "id": job.id,
                "status": job.status,
                "completed": min(job.completed, job.total),
                "total": job.total,
                "elapsed_seconds": job.elapsed_seconds,
                "current_question": job.current_question,
                "run_id": job.run_id,
                "error": job.error,
            }
        return JSONResponse(payload)

    @application.post("/evaluation/{job_id}/cancel")
    def cancel_evaluation(
        request: Request,
        job_id: str,
        _: None = Depends(verify_csrf),
    ) -> RedirectResponse:
        job = application.state.evaluation_jobs.get(job_id)
        if job is None or job.user_id != int(request.state.user["id"]):
            raise HTTPException(status_code=404, detail="Evaluation job not found")
        job.cancel_event.set()
        return RedirectResponse(f"/evaluation?job={job_id}", status_code=303)

    @application.get("/answers/{answer_id}", response_class=HTMLResponse)
    def answer_detail(request: Request, answer_id: int) -> HTMLResponse:
        row = connection.execute(
            "SELECT * FROM answers WHERE id = ? AND user_id = ?",
            (answer_id, int(request.state.user["id"])),
        ).fetchone()
        if row is None:
            return templates.TemplateResponse(
                request,
                "not_found.html",
                {"message": "That stored answer is not in your account."},
                status_code=404,
            )
        answer = dict(row)
        answer["supported"] = bool(answer["supported"])
        try:
            answer["citations"] = json.loads(str(answer["citations_json"]))
        except json.JSONDecodeError:
            answer["citations"] = []
        try:
            answer["retrieved"] = json.loads(str(answer["retrieved_json"]))
        except json.JSONDecodeError:
            answer["retrieved"] = []
        return templates.TemplateResponse(
            request,
            "answer_detail.html",
            {
                "answer": answer,
                "refusal_message": REFUSAL_MESSAGE,
                "page": "evaluation",
            },
        )

    @application.get("/usage", response_class=HTMLResponse)
    def usage_page(request: Request) -> HTMLResponse:
        rows = connection.execute(
            """
            SELECT usage_log.id, usage_log.created_at, usage_log.question_length,
                   usage_log.supported, usage_log.refusal_code, usage_log.refusal_reason,
                   usage_log.latency_ms, usage_log.model, users.username
            FROM usage_log
            LEFT JOIN users ON users.id = usage_log.user_id
            WHERE usage_log.event = 'ask'
            ORDER BY usage_log.id DESC
            LIMIT 500
            """
        ).fetchall()
        totals = connection.execute(
            """
            SELECT count(*) AS asks,
                   coalesce(sum(CASE WHEN supported = 1 THEN 1 ELSE 0 END), 0) AS answered,
                   coalesce(sum(CASE WHEN supported = 0 THEN 1 ELSE 0 END), 0) AS refused,
                   avg(latency_ms) AS average_latency
            FROM usage_log
            WHERE event = 'ask'
            """
        ).fetchone()
        answered = int(totals["answered"])
        refused = int(totals["refused"])
        average = totals["average_latency"]
        return templates.TemplateResponse(
            request,
            "usage.html",
            {
                "rows": [dict(row) for row in rows],
                "totals": {
                    "asks": int(totals["asks"]),
                    "answered": answered,
                    "refused": refused,
                    "average_latency": None if average is None else round(average),
                    "refusal_rate": (
                        round(refused / (answered + refused), 3)
                        if answered + refused
                        else None
                    ),
                },
                "page": "usage",
            },
        )

    @application.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request) -> HTMLResponse:
        brain = getattr(application.state, "brain", None)
        return templates.TemplateResponse(
            request,
            "settings.html",
            {
                "snapshot": settings_snapshot(settings),
                "allow_registration": settings.allow_registration,
                "database": str(settings.database),
                "registry": str(settings.registry),
                "brain_stats": brain.stats if brain is not None else None,
                "page": "settings",
            },
        )

    return application


app = create_app()


def main() -> None:
    import uvicorn

    settings = app.state.settings
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
