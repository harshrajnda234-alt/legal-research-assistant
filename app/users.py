"""User administration: create, list and reset local accounts.

Passwords are prompted for and never echoed or stored in plain text.  Usernames
are stored trimmed and lower-cased for new accounts; lookups are always
case-insensitive so ``Alice`` and ``alice`` are the same person.
"""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import sqlite3
import sys

from app.auth import hash_password
from app.db import init_db
from app.settings import load_settings

DEFAULT_SETTINGS = "settings.yaml"


def normalize_username(username: str) -> str:
    """Canonical new username: trimmed, lower-case, non-empty."""
    normalized = " ".join(username.strip().split()).lower()
    if not normalized:
        raise ValueError("username must not be empty")
    return normalized


def find_user(
    connection: sqlite3.Connection, username: str
) -> sqlite3.Row | None:
    normalized = username.strip()
    if not normalized:
        return None
    return connection.execute(
        "SELECT id, username, created_at FROM users "
        "WHERE username = ? COLLATE NOCASE",
        (normalized,),
    ).fetchone()


def create_user(connection: sqlite3.Connection, username: str, password: str) -> int:
    """Create a user and return the new id.  Raises ValueError on bad input."""
    username = normalize_username(username)
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    if find_user(connection, username) is not None:
        raise ValueError(f"user {username!r} already exists")
    cursor = connection.execute(
        "INSERT INTO users (username, password_hash) VALUES (?, ?)",
        (username, hash_password(password)),
    )
    connection.commit()
    return int(cursor.lastrowid)


def reset_password(
    connection: sqlite3.Connection, username: str, password: str
) -> str:
    """Replace one user's password and return the stored username."""
    user = find_user(connection, username)
    if user is None:
        raise ValueError(f"user {username!r} not found")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    connection.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (hash_password(password), int(user["id"])),
    )
    connection.commit()
    return str(user["username"])


def list_users(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    return connection.execute(
        "SELECT id, username, created_at FROM users ORDER BY username COLLATE NOCASE"
    ).fetchall()


def _prompt_password() -> str:
    password = getpass.getpass("Password: ")
    confirmation = getpass.getpass("Repeat password: ")
    if password != confirmation:
        raise ValueError("passwords do not match")
    return password


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.users")
    parser.add_argument(
        "--settings",
        default=os.environ.get("LEGAL_SETTINGS", DEFAULT_SETTINGS),
        help="path to settings.yaml",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create", help="create a user")
    create.add_argument("username")

    subparsers.add_parser("list", help="list users")

    reset = subparsers.add_parser(
        "reset-password", help="replace a user's password"
    )
    reset.add_argument("username")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_settings(Path(args.settings))
    connection = init_db(settings.database)
    try:
        if args.command == "list":
            users = list_users(connection)
            if not users:
                print("no users yet; create one with: python -m app.users create <username>")
                return 0
            print(f"{'id':>4}  {'username':<32}  created")
            for user in users:
                print(
                    f"{int(user['id']):>4}  {str(user['username']):<32}  "
                    f"{user['created_at']}"
                )
            return 0

        password = _prompt_password()
        if args.command == "create":
            user_id = create_user(connection, args.username, password)
            print(f"created user {args.username.strip().lower()!r} (id {user_id})")
        else:
            username = reset_password(connection, args.username, password)
            print(f"password reset for user {username!r}")
        return 0
    except (ValueError, EOFError, KeyboardInterrupt) as error:
        message = str(error) or "cancelled"
        print(f"error: {message}", file=sys.stderr)
        return 1
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
