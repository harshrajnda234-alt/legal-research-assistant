"""Login, signed sessions, CSRF, and user creation."""

from __future__ import annotations

import re

from app.auth import hash_password, read_session, verify_password
from app.users import create_user

from conftest import PASSWORD, Browser


def test_password_hash_roundtrip() -> None:
    encoded = hash_password(PASSWORD)
    assert encoded.startswith("scrypt$")
    assert PASSWORD not in encoded
    assert verify_password(PASSWORD, encoded) is True
    assert verify_password("wrong password", encoded) is False
    assert verify_password(PASSWORD, "not-a-hash") is False


def test_create_user_rejects_duplicates_and_short_passwords(browser: Browser) -> None:
    import pytest

    with pytest.raises(ValueError, match="already exists"):
        create_user(browser.connection, "alice", PASSWORD)
    with pytest.raises(ValueError, match="at least 8"):
        create_user(browser.connection, "charlie", "short")


def test_wrong_password_rejected(browser: Browser) -> None:
    browser.client.cookies.clear()
    page = browser.client.get("/login")
    token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
    response = browser.client.post(
        "/login",
        data={
            "username": "alice",
            "password": "not the password",
            "csrf_token": token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert response.status_code == 401
    assert "Invalid username or password" in response.text
    assert browser.client.get("/", follow_redirects=False).status_code == 303


def test_protected_pages_redirect_to_login(browser: Browser) -> None:
    browser.client.cookies.clear()
    section_id = browser.section_ids["it-act-2000#66C"]
    for path in ("/", "/library", "/threads", f"/section/{section_id}"):
        response = browser.client.get(path, follow_redirects=False)
        assert response.status_code == 303, path
        assert response.headers["location"].startswith("/login?next="), path


def test_login_sets_session_and_logout_clears_it(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/")
    assert response.status_code == 200
    assert "alice" in response.text
    assert "Log out" in response.text

    browser.logout()
    response = browser.client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login")


def test_csrf_is_required_on_post(browser: Browser) -> None:
    browser.login()
    response = browser.client.post(
        "/logout", data={}, follow_redirects=False
    )
    assert response.status_code == 403


def test_tampered_session_cookie_is_rejected(browser: Browser) -> None:
    browser.login()
    cookie = browser.client.cookies.get("legal_session")
    assert cookie
    browser.client.cookies.set(
        "legal_session",
        cookie[:-4] + "AAAA",
        domain="testserver.local",
        path="/",
    )
    response = browser.client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login")


def test_session_payload_is_signed(browser: Browser) -> None:
    browser.login()
    secret = browser.app.state.session_secret
    token = browser.client.cookies.get("legal_session")
    assert token
    session = read_session(secret, token)
    assert session is not None
    assert session.user_id == browser.alice_id
    assert read_session("another-secret", token) is None


def test_register_page_renders(browser: Browser) -> None:
    browser.client.cookies.clear()
    response = browser.client.get("/register")
    assert response.status_code == 200
    assert "Create account" in response.text
    assert 'name="csrf_token"' in response.text


def test_register_creates_user_and_logs_in(browser: Browser) -> None:
    browser.client.cookies.clear()
    page = browser.client.get("/register")
    assert page.status_code == 200
    token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
    response = browser.client.post(
        "/register",
        data={
            "username": "newuser",
            "password": "newuser-secret",
            "csrf_token": token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303, response.text
    assert response.headers["location"] == "/"
    # New user can now access protected pages.
    response = browser.client.get("/", follow_redirects=False)
    assert response.status_code == 200
    assert "newuser" in response.text


def test_register_rejects_duplicate_and_short_password(browser: Browser) -> None:
    browser.client.cookies.clear()
    token = browser.csrf("/register")
    # Short password.
    response = browser.client.post(
        "/register",
        data={
            "username": "shortpw",
            "password": "short",
            "csrf_token": token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "at least 8" in response.text
    # Duplicate user.
    response = browser.client.post(
        "/register",
        data={
            "username": "alice",
            "password": PASSWORD,
            "csrf_token": token,
            "next": "/",
        },
        follow_redirects=False,
    )
    assert response.status_code == 409
    assert "already exists" in response.text


def test_register_requires_csrf(browser: Browser) -> None:
    response = browser.client.post(
        "/register", data={"username": "x", "password": "x1234567"}, follow_redirects=False
    )
    assert response.status_code == 403
