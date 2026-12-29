"""Tests for the question page: serves at "/", links fabric/static assets,
and processes questions via GET parameter."""

from conftest import Browser


def test_question_page_renders(browser: Browser) -> None:
    """The root path serves the question page with fabric assets."""
    browser.login()
    response = browser.client.get("/")
    assert response.status_code == 200
    html = response.text
    assert '<link rel="stylesheet" href="/static/css/fabric.css">' in html
    assert '<script src="/static/js/fabric.js"></script>' in html
    assert '<canvas id="fabric-canvas"' in html
    assert "IT Act 2000" in html
    assert "DPDP Act 2023" in html
    assert "SPDI Rules 2011" in html
    assert "DPDP Rules 2025" in html
    assert "Ask the bare Acts" in html


def test_question_static_files_served(browser: Browser) -> None:
    for path in (
        "/static/js/fabric.js",
        "/static/css/fabric.css",
    ):
        response = browser.client.get(path)
        assert response.status_code == 200, path
        assert len(response.content) > 0


def test_home_survives_missing_retriever_error_state(browser: Browser) -> None:
    browser.login()
    del browser.app.state.retriever_error
    browser.app.state.retriever = None
    response = browser.client.get("/")
    assert response.status_code == 200
    assert "Ask the" in response.text


def test_healthz_is_public_and_reports_corpus_state(browser: Browser) -> None:
    response = browser.client.get("/healthz", follow_redirects=False)
    assert response.status_code == 503  # fixture has sections but no embedded chunks
    payload = response.json()
    assert payload["status"] == "empty"
    assert payload["corpus_ready"] is False
    assert payload["version"] == "1.1.0"
    assert payload["sections"] + payload["schedules"] == len(browser.section_ids)
