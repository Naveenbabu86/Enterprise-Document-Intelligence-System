"""Document Portal public response contracts."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator


class AskRequest(BaseModel):
    """Validates incoming chat questions and conversation options."""
    question: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=12)
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class ConversationRename(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class SourceHit(BaseModel):
    """Cited source passage returned with a chat answer."""
    document: str
    page: int
    score: float
    excerpt: str
    sha256: str | None = None


class ChatResponse(BaseModel):
    """Chat answer, answer type, citations, and conversation metadata."""
    answer: str
    sources: list[SourceHit]
    session_id: str | None
    mode: Literal["google", "groq", "openai"]
    answer_kind: Literal["document", "general"] = "document"


class DocumentAnalysis(BaseModel):
    """Structured analysis metadata and summary."""
    title: str
    summary: str
    keywords: list[str]
    language: str
    page_count: int
    mode: str


class ChangeItem(BaseModel):
    """One page or section comparison result."""
    page: int
    changed: bool
    summary: str
    reference_page: int | None = None
    actual_page: int | None = None


class ComparisonOverview(BaseModel):
    """Overall comparison summary, differences, and similarities."""
    overview: str
    differences: list[str]
    similarities: list[str]


class CompareResponse(BaseModel):
    """Structured document-comparison response."""
    changes: list[ChangeItem]
    reference_pages: int
    actual_pages: int
    mode: str
    comparison_kind: Literal["pages", "document", "sections"] = "pages"
    overview: ComparisonOverview | None = None
    reference_sections: list[str] = Field(default_factory=list)
    actual_sections: list[str] = Field(default_factory=list)


DocumentWorkflow = Literal["analysis", "compare"]
ReviewStatus = Literal["approved", "changes_requested"]
MAX_CUSTOM_INSTRUCTIONS = 1200


class InstructionPreference(BaseModel):
    """User-supplied workflow instruction preference."""
    instructions: Annotated[str, StringConstraints(max_length=MAX_CUSTOM_INSTRUCTIONS, strip_whitespace=True)]


class InstructionDefaults(BaseModel):
    """Saved defaults for supported workflows."""
    analysis: str = ""
    compare: str = ""


class ReviewDecision(BaseModel):
    """Validated approval or change request and note."""
    status: ReviewStatus
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""

    @model_validator(mode="after")
    def require_change_note(self):
        """Validates change note."""
        if self.status == "changes_requested" and not self.note:
            raise ValueError("Describe the changes you want.")
        return self


class ResultReview(BaseModel):
    """Stored review record and revision metadata."""
    review_id: str
    workflow: DocumentWorkflow
    status: ReviewStatus | Literal["pending"] = "pending"
    note: str = ""
    created_at: str
    reviewed_at: str | None = None
    revises_review_id: str | None = None


class SavedReportInfo(ResultReview):
    """Report-list item and review status."""
    filenames: list[str]


class SavedReport(SavedReportInfo):
    """Saved report details and generated result."""
    result: DocumentAnalysis | CompareResponse


class SavedReportPage(BaseModel):
    """Paginated report-list response."""
    reports: list[SavedReportInfo]
    next_offset: int | None