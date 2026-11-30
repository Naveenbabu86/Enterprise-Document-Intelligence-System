"""Store generated reports and their review decisions together."""

from hashlib import sha256
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException

from app.ai_module.schemas import (
    CompareResponse, DocumentAnalysis, DocumentWorkflow, ResultReview, ReviewDecision,
    SavedReport, SavedReportInfo, SavedReportPage,
)
from app.security import SESSION_RE
from app.services.session_storage import SessionStorage, utc_now


class ResultReviewStore:
    """Report and review persistence, retrieval, and filtering."""
    def __init__(self, root: Path):
        """Initializes ResultReviewStore and stores its dependencies, settings, and runtime state."""
        self.root = root
        self.lock = Lock()

    def _owner_folder(self, owner: str) -> Path:
        """Returns the storage folder for one report owner."""
        return self.root / sha256(owner.encode("utf-8")).hexdigest()

    def create(
        self, owner: str, workflow: DocumentWorkflow, source_files: list[list[str]],
        result: DocumentAnalysis | CompareResponse, revises_review_id: str | None = None,
    ) -> str:
        """Stores a generated report and returns its review ID."""
        review = ResultReview(
            review_id=uuid4().hex, workflow=workflow, created_at=utc_now(), revises_review_id=revises_review_id,
        )
        with self.lock:
            SessionStorage.write_json(self._owner_folder(owner) / f"{review.review_id}.json", {
                **review.model_dump(), "owner": owner, "source_files": source_files, "result": result.model_dump(),
            })
        return review.review_id

    def _owned_record(self, review_id: str, owner: str) -> tuple[Path, dict]:
        """Loads a report record only when it belongs to the owner."""
        if not SESSION_RE.fullmatch(review_id):
            raise HTTPException(404, "Review not found")
        path = self._owner_folder(owner) / f"{review_id}.json"
        if not path.is_file():
            path = self.root / f"{review_id}.json"  # Review-only records created by earlier versions.
        record = SessionStorage.read_json(path, fallback={})
        if record.get("owner") != owner:
            raise HTTPException(404, "Review not found")
        return path, record

    def get(self, review_id: str, owner: str) -> ResultReview:
        """Returns a review record after checking that it belongs to the owner."""
        with self.lock:
            _, record = self._owned_record(review_id, owner)
        return ResultReview.model_validate(record)

    def get_report(self, review_id: str, owner: str) -> SavedReport:
        """Returns the saved report details and source filenames."""
        with self.lock:
            _, record = self._owned_record(review_id, owner)
        if "result" not in record:
            raise HTTPException(404, "Report not found")
        return SavedReport.model_validate({**record, "filenames": self._filenames(record)})

    @staticmethod
    def _filenames(record: dict) -> list[str]:
        """Returns the source filenames stored in a report record."""
        return [name for name, _ in record["source_files"]]

    def list_reports(
        self, owner: str, query: str, workflow: DocumentWorkflow | None, offset: int, limit: int,
    ) -> SavedReportPage:
        """Filters and paginates the owner's saved reports."""
        search = query.strip().casefold()
        matches = []
        for path in self._owner_folder(owner).glob("*.json"):
            if not SESSION_RE.fullmatch(path.stem):
                continue
            with self.lock:
                record = SessionStorage.read_json(path, fallback={})
            if record.get("owner") != owner or "result" not in record:
                continue
            if workflow is not None and record["workflow"] != workflow:
                continue
            filenames = self._filenames(record)
            if search and not any(search in filename.casefold() for filename in filenames):
                continue
            matches.append(SavedReportInfo.model_validate({**record, "filenames": filenames}))
        matches.sort(key=lambda report: (report.created_at, report.review_id), reverse=True)
        end = offset + limit
        return SavedReportPage(reports=matches[offset:end], next_offset=end if end < len(matches) else None)

    def revision_note(self, review_id: str, owner: str, workflow: DocumentWorkflow, source_files: list[list[str]]) -> str:
        """Returns applicable reviewer feedback for a requested revision."""
        with self.lock:
            _, record = self._owned_record(review_id, owner)
        review = ResultReview.model_validate(record)
        if review.workflow != workflow or record.get("source_files") != source_files:
            raise HTTPException(409, "Regenerate this result with the original files in the same order.")
        if review.status != "changes_requested" or not review.note:
            raise HTTPException(409, "Save a change request before generating a revision.")
        return review.note

    def decide(self, review_id: str, owner: str, decision: ReviewDecision) -> ResultReview:
        """Persists an approval or change request and its review note."""
        with self.lock:
            path, record = self._owned_record(review_id, owner)
            review = ResultReview.model_validate(record)
            if (review.status, review.note) != (decision.status, decision.note):
                review.status = decision.status
                review.note = decision.note
                review.reviewed_at = utc_now()
                SessionStorage.write_json(path, {**record, **review.model_dump()})
            return review
