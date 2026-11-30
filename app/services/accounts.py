"""SQLite storage for local accounts and browser login sessions."""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path


LOGIN_COOKIE = "edis_login"
SESSION_SECONDS = 8 * 60 * 60


def _password_hash(password: str, salt: bytes) -> bytes:
    """Creates a salted password hash for secure credential storage."""
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=2**15, r=8, p=3,
        maxmem=64 * 1024 * 1024, dklen=32,
    )


def _token_hash(token: str) -> bytes:
    """Hashes a browser-session token before it is stored."""
    return hashlib.sha256(token.encode("utf-8")).digest()


class AccountStore:
    """SQLite accounts and authenticated browser sessions."""
    def __init__(self, path: Path):
        """Initializes AccountStore and stores its dependencies, settings, and runtime state."""
        self.path = path

    def initialize(self) -> None:
        """Creates the account and browser-session tables when needed."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY NOT NULL,
                    username TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    email TEXT,
                    name TEXT,
                    theme TEXT NOT NULL DEFAULT 'dark'
                )
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(accounts)")}
            if "email" not in columns:
                db.execute("ALTER TABLE accounts ADD COLUMN email TEXT")
            if "name" not in columns:
                db.execute("ALTER TABLE accounts ADD COLUMN name TEXT")
            if "theme" not in columns:
                db.execute("ALTER TABLE accounts ADD COLUMN theme TEXT NOT NULL DEFAULT 'dark'")
            db.execute("""
                CREATE TABLE IF NOT EXISTS login_sessions (
                    token_hash BLOB PRIMARY KEY NOT NULL,
                    account_id TEXT NOT NULL REFERENCES accounts(id),
                    expires_at INTEGER NOT NULL
                )
            """)

    def signup(self, username: str, password: str, *, name: str, email: str | None = None) -> str | None:
        """Validates and stores a new account."""
        owner = f"account:{uuid.uuid4().hex}"
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(password, salt)
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute(
                """INSERT INTO accounts (id, username, salt, password_hash, email, name)
                   VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(username) DO NOTHING""",
                (owner, username, salt, password_hash, email, name),
            )
            return owner if result.rowcount == 1 else None

    def verify(self, username: str, password: str) -> str | None:
        """Checks the password and returns the account ID when the credentials match."""
        with closing(sqlite3.connect(self.path)) as db:
            account = db.execute(
                "SELECT id, salt, password_hash FROM accounts WHERE username = ?", (username,),
            ).fetchone()
        owner, salt, expected = account if account else (None, bytes(16), bytes(32))
        return owner if secrets.compare_digest(_password_hash(password, salt), expected) else None

    def profile(self, owner: str) -> dict | None:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            profile = db.execute("SELECT username, name, email, theme FROM accounts WHERE id = ?", (owner,)).fetchone()
            return dict(profile) if profile else None

    def save_theme(self, owner: str, theme: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE accounts SET theme = ? WHERE id = ?", (theme, owner))

    def change_password(self, owner: str, token: str, current: str, new: str) -> bool:
        with closing(sqlite3.connect(self.path)) as db:
            account = db.execute("SELECT salt, password_hash FROM accounts WHERE id = ?", (owner,)).fetchone()
            if not account or not secrets.compare_digest(_password_hash(current, account[0]), account[1]):
                return False
            salt = secrets.token_bytes(16)
            password_hash = _password_hash(new, salt)
            token_hash = _token_hash(token)
            with db:
                changed = db.execute(
                    """UPDATE accounts SET salt = ?, password_hash = ?
                       WHERE id = ? AND salt = ? AND password_hash = ? AND EXISTS (
                           SELECT 1 FROM login_sessions WHERE token_hash = ? AND account_id = ? AND expires_at > ?
                       )""",
                    (salt, password_hash, owner, *account, token_hash, owner, int(time.time())),
                )
                if changed.rowcount != 1:
                    return False
                db.execute("DELETE FROM login_sessions WHERE account_id = ? AND token_hash != ?", (owner, token_hash))
                return True

    def start_session(self, owner: str, previous_token: str | None) -> str:
        """Creates a new browser session and replaces any previous token."""
        token = secrets.token_hex(32)
        now = int(time.time())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("DELETE FROM login_sessions WHERE expires_at <= ?", (now,))
            if previous_token:
                db.execute("DELETE FROM login_sessions WHERE token_hash = ?", (_token_hash(previous_token),))
            db.execute(
                "INSERT INTO login_sessions (token_hash, account_id, expires_at) VALUES (?, ?, ?)",
                (_token_hash(token), owner, now + SESSION_SECONDS),
            )
        return token

    def session_owner(self, token: str | None) -> str | None:
        """Finds the owner of a valid, unexpired browser-session token."""
        if not token:
            return None
        with closing(sqlite3.connect(self.path)) as db:
            session = db.execute(
                "SELECT account_id FROM login_sessions WHERE token_hash = ? AND expires_at > ?",
                (_token_hash(token), int(time.time())),
            ).fetchone()
        return session[0] if session else None

    def end_session(self, token: str | None) -> None:
        """Removes the browser session associated with the token."""
        if token:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("DELETE FROM login_sessions WHERE token_hash = ?", (_token_hash(token),))
