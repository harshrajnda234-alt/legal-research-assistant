"""Password hashing, signed session cookies and CSRF verification.

Passwords use ``hashlib.scrypt`` with a per-password salt.  The encoded hash
never contains the plain password.  Sessions are stateless signed cookies:
a base64url JSON payload plus an HMAC-SHA256 signature, both keyed by
``LEGAL_SESSION_SECRET``.

When ``LEGAL_SESSION_SECRET`` is not set, a random secret is generated once in
``data/.session_secret`` (mode 0600) and reused across restarts.  With
``LEGAL_ENV=production`` and no secret file path, startup fails with a clear
message instead of silently rotating sessions.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request

SESSION_COOKIE = "legal_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
CSRF_FIELD = "csrf_token"

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SCRYPT_MAXMEM = 64 * 1024 * 1024

_DEV_SECRET = secrets.token_urlsafe(48)


class AuthError(ValueError):
    """A credential or session value was malformed."""


@dataclass(frozen=True)
class Session:
    user_id: int | None
    csrf: str
    expires_at: int


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def hash_password(password: str) -> str:
    """Return a salted scrypt hash in a self-describing text format."""
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
        maxmem=SCRYPT_MAXMEM,
    )
    return (
        f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}"
        f"${_b64encode(salt)}${_b64encode(digest)}"
    )


def verify_password(password: str, encoded: str) -> bool:
    """Check a password against a hash; malformed hashes simply fail."""
    try:
        scheme, n, r, p, salt_text, digest_text = encoded.split("$", 5)
        if scheme != "scrypt":
            return False
        salt = _b64decode(salt_text)
        expected = _b64decode(digest_text)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
            maxmem=SCRYPT_MAXMEM,
        )
    except (TypeError, ValueError, MemoryError):
        return False
    return hmac.compare_digest(actual, expected)


def production_mode() -> bool:
    return os.environ.get("LEGAL_ENV", "").strip().lower() in {"production", "prod"}


def _file_secret(path: Path) -> str:
    """Read or create a persistent secret file with owner-only permissions."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            secret = path.read_text(encoding="utf-8").strip()
            if not secret:
                raise RuntimeError(
                    f"session secret file {path} is empty; delete it and restart"
                )
            return secret
        secret = secrets.token_urlsafe(48)
        try:
            descriptor = os.open(
                path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError:  # another process won the race
            return _file_secret(path)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(secret + "\n")
        os.chmod(path, 0o600)
        return secret
    except OSError as error:
        raise RuntimeError(
            f"could not read or create the session secret at {path}: {error}"
        ) from error


def session_secret(path: Path | None = None) -> str:
    """Return the signing secret or fail loudly when no persistent file is usable."""
    secret = os.environ.get("LEGAL_SESSION_SECRET", "").strip()
    if secret:
        return secret
    if path is not None:
        return _file_secret(path)
    if production_mode():
        raise RuntimeError(
            "LEGAL_SESSION_SECRET is required when LEGAL_ENV=production. "
            "Generate one with: python -c \"import secrets; "
            "print(secrets.token_urlsafe(48))\" and export it before starting "
            "the server."
        )
    return _DEV_SECRET


def create_session(
    secret: str, user_id: int | None, csrf: str | None = None
) -> tuple[str, Session]:
    """Create a signed session token and its decoded value."""
    session = Session(
        user_id=user_id,
        csrf=csrf or secrets.token_urlsafe(32),
        expires_at=int(time.time()) + SESSION_TTL_SECONDS,
    )
    payload = json.dumps(
        {
            "uid": session.user_id,
            "csrf": session.csrf,
            "exp": session.expires_at,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    body = _b64encode(payload)
    signature = _b64encode(
        hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    )
    return f"{body}.{signature}", session


def read_session(secret: str, token: str) -> Session | None:
    """Verify a session token and return it, or None when invalid/expired."""
    try:
        body, signature = token.split(".", 1)
        expected = _b64encode(
            hmac.new(
                secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
            ).digest()
        )
        if not hmac.compare_digest(signature, expected):
            return None
        payload = json.loads(_b64decode(body))
        user_id = payload.get("uid")
        csrf = payload.get("csrf")
        expires_at = int(payload.get("exp", 0))
        if user_id is not None and not isinstance(user_id, int):
            return None
        if not isinstance(csrf, str) or not csrf:
            return None
        if expires_at <= int(time.time()):
            return None
        return Session(user_id=user_id, csrf=csrf, expires_at=expires_at)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def load_user(
    connection: sqlite3.Connection, user_id: int | None
) -> sqlite3.Row | None:
    if user_id is None:
        return None
    return connection.execute(
        "SELECT id, username, created_at FROM users WHERE id = ?", (user_id,)
    ).fetchone()


async def verify_csrf(request: Request) -> None:
    """FastAPI dependency for every state-changing form post."""
    session = getattr(request.state, "session", None)
    token = request.headers.get("x-csrf-token", "")
    if not token:
        form = await request.form()
        token = str(form.get(CSRF_FIELD, ""))
    if (
        session is None
        or not token
        or not hmac.compare_digest(token, session.csrf)
    ):
        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token")


def safe_next(value: str, default: str = "/") -> str:
    """Only allow same-site relative redirects outside auth/whitespace traps."""
    if (
        value.startswith("/")
        and not value.startswith("//")
        and not any(ch.isspace() for ch in value)
        and "%20" not in value
        and not value.startswith("/login")
        and not value.startswith("/register")
    ):
        return value
    return default
