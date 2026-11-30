"""Bounded, owner-scoped background work for a single app process."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from langchain_core.exceptions import OutputParserException
from structlog import get_logger

from app.utils.custom_logger import LOGGER_NAME
from app.utils.provider_errors import provider_failure

logger = get_logger(LOGGER_NAME)


@dataclass
class Job:
    """Lifecycle state, result, or error of one background operation."""
    owner: str
    size_bytes: int
    status: Literal["queued", "running", "succeeded", "failed"] = "queued"
    outcome: dict | None = None
    finished_at: float | None = None


class BackgroundJobs:
    """Bounded background execution and owner-scoped status."""
    max_outstanding = 8
    max_queued_bytes = 96 * 1024 * 1024
    retention_seconds = 1800
    max_retained = 128

    def __init__(self, max_per_user: int):
        """Initializes BackgroundJobs and stores its dependencies, settings, and runtime state."""
        self.max_per_user = max_per_user
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="edis-job")

    def _prune(self) -> None:
        """Removes old completed jobs when the job store reaches its limit."""
        now = monotonic()
        finished = []
        for job_id, job in list(self._jobs.items()):
            if job.finished_at is not None:
                if now - job.finished_at >= self.retention_seconds:
                    del self._jobs[job_id]
                else:
                    finished.append((job.finished_at, job_id))
        for _, job_id in sorted(finished)[:max(0, len(finished) - self.max_retained)]:
            del self._jobs[job_id]

    def submit(self, owner: str, size_bytes: int, work: Callable[[], dict]) -> str:
        """Checks queue limits and schedules work for the owner."""
        with self._lock:
            self._prune()
            active = [job for job in self._jobs.values() if job.finished_at is None]
            if sum(job.owner == owner for job in active) >= self.max_per_user:
                raise HTTPException(429, "You already have background jobs running. Try again after they finish.")
            if len(active) >= self.max_outstanding or size_bytes + sum(job.size_bytes for job in active) > self.max_queued_bytes:
                raise HTTPException(429, "The background queue is full. Please try again shortly.")
            job_id = uuid4().hex
            self._jobs[job_id] = Job(owner, size_bytes)
            try:
                self._pool.submit(copy_context().run, self._run, job_id, work)
            except RuntimeError:
                del self._jobs[job_id]
                raise HTTPException(503, "Background workers are unavailable.") from None
        return job_id

    def _run(self, job_id: str, work: Callable[[], dict]) -> None:
        """Runs a submitted job and records its result or failure."""
        with self._lock:
            self._jobs[job_id].status = "running"
        try:
            outcome = work()
        except Exception as error:
            failure = provider_failure(error)
            if isinstance(error, HTTPException):
                detail, status = error.detail, error.status_code
            elif failure is not None:
                detail, status = failure.detail, failure.status_code
            elif isinstance(error, OutputParserException):
                detail, status = "The AI returned an invalid response. Please try again.", 502
            else:
                detail, status = "The background operation failed. Please try again.", 500
            logger.warning("background_job_failed", job_id=job_id, error_type=type(error).__name__, status_code=status)
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.outcome = {"detail": detail, "status_code": status}
                job.finished_at = monotonic()
        else:
            with self._lock:
                job = self._jobs[job_id]
                job.status = "succeeded"
                job.outcome = outcome
                job.finished_at = monotonic()

    def get(self, job_id: str, owner: str) -> dict:
        """Returns a job's status and result when it belongs to the owner."""
        with self._lock:
            self._prune()
            job = self._jobs.get(job_id)
            if job is None or job.owner != owner:
                raise HTTPException(404, "Background job not found.")
            return {"job_id": job_id, "status": job.status, **(job.outcome or {})}

    def shutdown(self) -> None:
        """Stops the background worker pool cleanly."""
        self._pool.shutdown(wait=True)
