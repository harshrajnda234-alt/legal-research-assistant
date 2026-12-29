"""Tests for the fabric background integration: pages render, static files
served, the animation is optional, and the printable note omits it."""

import re
from pathlib import Path

from conftest import Browser

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def test_ask_page_renders_with_fabric_assets(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/")
    assert response.status_code == 200
    html = response.text
    assert '<link rel="stylesheet" href="/static/css/fabric.css">' in html
    assert '<script src="/static/js/fabric.js"></script>' in html
    assert '<canvas id="fabric-canvas"' in html
    assert 'data-page="ask"' in html
    assert 'searching-indicator' in html


def test_section_page_renders(browser: Browser) -> None:
    browser.login()
    section_id = browser.section_ids["it-act-2000#66C"]
    response = browser.client.get(f"/section/{section_id}")
    assert response.status_code == 200
    assert 'data-page="section"' in response.text


def test_library_page_renders(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/library")
    assert response.status_code == 200


def test_threads_page_renders(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/threads")
    assert response.status_code == 200


def test_login_page_renders(browser: Browser) -> None:
    response = browser.client.get("/login")
    assert response.status_code == 200


def test_static_files_served(browser: Browser) -> None:
    for path in ("/static/js/fabric.js", "/static/css/fabric.css"):
        response = browser.client.get(path)
        assert response.status_code == 200, path
        assert len(response.content) > 0


def test_fabric_is_optional_no_server_dependency(browser: Browser) -> None:
    """Settings and templates must not require fabric to function."""
    from app.settings import load_settings

    settings = load_settings()
    assert not hasattr(settings, "fabric")
    raw = settings.__dict__ if hasattr(settings, "__dict__") else {}
    for key in raw:
        assert "fabric" not in key.lower(), key

    browser.login()
    response = browser.client.get("/")
    assert response.status_code == 200
    assert "Ask the" in response.text
    assert "Acts." in response.text


def test_canvas_is_visible_above_the_page_background() -> None:
    """The canvas must not be hidden behind the opaque page background.

    The canvas must not be at ``z-index: -1`` behind an opaque body, which
    would make the fabric invisible.
    """
    css = (STATIC_DIR / "css/fabric.css").read_text(encoding="utf-8")
    js = (STATIC_DIR / "js/fabric.js").read_text(encoding="utf-8")

    assert "z-index: -1" not in css
    assert "z-index: 0" in css
