"""SQLite-backed request budgets for authenticated work and login attempts."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import time

from fastapi import HTTPException

from app.config.config import Settings


class RequestLimits:
    """Database-backed request-budget enforcement."""
    def __init__(self, path: Path, settings: Settings):
        """Initializes RequestLimits and stores its dependencies, settings, and runtime state."""
        self.path = path
        self.settings = settings

    def workload(self, owner: str) -> None:
        """Checks and consumes the authenticated-work request budget."""
        self._consume("workload", owner, (
            (60, self.settings.requests_per_minute, "Request rate limit reached. Try again shortly."),
            (86400, self.settings.requests_per_day, "Daily request quota reached."),
        ))

    def auth(self, client: str) -> None:
        """Checks and consumes the authentication-attempt budget."""
        self._consume("auth", client, (
            (60, self.settings.auth_attempts_per_minute, "Too many sign-in or signup attempts. Try again shortly."),
        ))

    def _consume(self, category: str, subject: str, limits: tuple[tuple[int, int, str], ...]) -> None:
        """Atomically consumes a request budget and rejects exhausted limits."""
        subject_key = sha256(subject.encode("utf-8")).hexdigest()
        now = int(time())
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS request_buckets (
                    category TEXT NOT NULL, subject TEXT NOT NULL, duration INTEGER NOT NULL,
                    expires INTEGER NOT NULL, used INTEGER NOT NULL,
                    PRIMARY KEY (category, subject, duration, expires)
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS request_bucket_expiry ON request_buckets (expires)")
            db.execute("DELETE FROM request_buckets WHERE expires <= ?", (now,))
            for duration, allowance, message in limits:
                expires = (now // duration + 1) * duration
                key = (category, subject_key, duration, expires)
                used = db.execute("""
                    SELECT used FROM request_buckets
                    WHERE category = ? AND subject = ? AND duration = ? AND expires = ?
                """, key).fetchone()
                if used is not None and used[0] >= allowance:
                    raise HTTPException(429, message, headers={"Retry-After": str(expires - now)})
                db.execute("""
                    INSERT INTO request_buckets (category, subject, duration, expires, used) VALUES (?, ?, ?, ?, 1)
                    ON CONFLICT (category, subject, duration, expires) DO UPDATE SET used = used + 1
                """, key)
