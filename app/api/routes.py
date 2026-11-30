"""Small, documented FastAPI interface; no path traversal or exception detail leakage."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from structlog import get_logger

from app.config.config import Settings
from app.utils.custom_logger import LOGGER_NAME
from app.utils.langsmith_tracing import trace_operation
from app.ai_module.schemas import (
    MAX_CUSTOM_INSTRUCTIONS, AskRequest, ChatResponse, CompareResponse, ConversationRename, DocumentAnalysis, DocumentWorkflow,
    InstructionDefaults, InstructionPreference, ResultReview, ReviewDecision, SavedReport, SavedReportPage,
)
from app.security import current_user, get_settings, require_session_id
from app.ai_module.document_ingestion import read_upload_bytes
from app.services.document_workflows import PortalService
from app.services.report_export import export_report

router = APIRouter(prefix="/api", tags=["Document Portal"])
logger = get_logger(LOGGER_NAME)


@contextmanager
def track_operation(operation: str, label: str, **details):
    """Logs and traces the start, success, or failure of an API operation."""
    started = perf_counter()
    logger.info("operation_started", message=f"{label} started.", operation=operation, **details)
    try:
        with trace_operation(operation):
            yield
    except Exception as error:
        logger.warning(
            "operation_failed",
            message=f"{label} stopped before it could finish. Look for the error with the same request ID.",
            operation=operation,
            duration_ms=round((perf_counter() - started) * 1000, 1),
            status_code=getattr(error, "status_code", None),
            error_type=type(error).__name__,
        )
        raise
    else:
        logger.info(
            "operation_completed",
            message=f"{label} finished successfully.",
            operation=operation,
            duration_ms=round((perf_counter() - started) * 1000, 1),
        )


def get_portal(request: Request) -> PortalService:
    """Returns the portal service stored on the application."""
    return request.app.state.portal


User = Annotated[str, Depends(current_user)]
Portal = Annotated[PortalService, Depends(get_portal)]
Conf = Annotated[Settings, Depends(get_settings)]
CustomInstructions = Annotated[str, Form(max_length=MAX_CUSTOM_INSTRUCTIONS)]
RevisionOf = Annotated[str | None, Form(pattern=r"^[a-f0-9]{32}$")]


def metered_user(user: User, portal: Portal) -> str:
    """Checks request limits for the authenticated user."""
    portal.request_limits.workload(user)
    return user


MeteredUser = Annotated[str, Depends(metered_user)]


def submit_job(portal: PortalService, owner: str, size_bytes: int, operation: str, label: str, work: Callable[[], dict]):
    """Queues work for background execution and returns its job location."""
    def run() -> dict:
        """Runs the queued work inside operation tracking."""
        with track_operation(operation, label):
            return work()

    job_id = portal.jobs.submit(owner, size_bytes, run)
    return JSONResponse(
        status_code=202, content={"job_id": job_id, "status": "queued"},
        headers={"Location": f"/api/jobs/{job_id}", "Cache-Control": "no-store"},
    )


def document_job_result(run: Callable[[], tuple[DocumentAnalysis | CompareResponse, str]]) -> dict:
    """Returns the result of a completed document background job."""
    result, review_id = run()
    return {"result": result.model_dump(mode="json"), "review_id": review_id}


def _chat_event_stream(events: Iterator[dict], operation: str, label: str) -> StreamingResponse:
    """Encodes chat events as server-sent events and tracks failures."""
    def encode(event: dict) -> str:
        """Encodes one event as a server-sent event frame."""
        return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    def generate():
        """Yields event frames and converts stream failures into error events."""
        try:
            with track_operation(operation, label):
                for event in events:
                    yield encode(event)
        except HTTPException as error:
            yield encode({"type": "error", "message": error.detail})
        except Exception as error:
            logger.exception(
                "chat_stream_failed", error_type=type(error).__name__,
                message="The chat stream ended unexpectedly.",
            )
            yield encode({"type": "error", "message": "The reply could not be completed. Please try again."})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.get("/health")
def health() -> dict:
    """Returns the service health status."""
    return {"status": "ok", "service": "document-portal-v2"}


@router.get("/dataset/session")
def saved_dataset_session(user: User, portal: Portal, response: Response) -> dict:
    """Returns the user's existing server-dataset knowledge base, if present."""
    response.headers["Cache-Control"] = "no-store"
    return {"session": portal.saved_dataset_session(user)}


@router.get("/dataset/files")
def dataset_files(user: User, portal: Portal, request: Request, response: Response) -> dict:
    """List dataset files without parsing or indexing them."""
    response.headers["Cache-Control"] = "no-store"
    files = [path.relative_to(portal.settings.dataset_dir).as_posix() for path in portal.document_ingestion.dataset_files()]
    request.state.request_log_details = {"file_count": len(files)}
    return {"files": files}


@router.post("/dataset/knowledge-bases", status_code=202)
def create_dataset_knowledge_base(
    user: MeteredUser, portal: Portal, name: Annotated[str, Query(max_length=80)],
) -> Response:
    """Queue creation and indexing of a named knowledge base from the dataset."""
    name = name.strip()
    if not name:
        raise HTTPException(422, "Enter a name for the knowledge base.")
    return submit_job(portal, user, 0, "create_dataset_knowledge_base", "Dataset knowledge base creation", lambda: {
        "result": portal.create_dataset_knowledge_base(user, name),
    })


@router.get("/sessions")
def list_sessions(user: User, portal: Portal, request: Request, response: Response) -> dict:
    """Lists sessions."""
    response.headers["Cache-Control"] = "no-store"
    sessions = portal.list_knowledge_bases(user)
    request.state.request_log_details = {"knowledge_base_count": len(sessions)}
    return {"sessions": sessions}


@router.post("/sessions", status_code=201)
def create_session(
    user: User, portal: Portal, name: Annotated[str, Query(max_length=80)] = "My Knowledge Base",
) -> dict:
    """Creates session."""
    return portal.create_session(user, name)


@router.get("/sessions/{session_id}")
def session_detail(session_id: str, user: User, portal: Portal, response: Response) -> dict:
    """Returns details for an owned knowledge base."""
    response.headers["Cache-Control"] = "no-store"
    return portal.session_detail(require_session_id(session_id), user)



@router.delete(
    "/sessions/{session_id}",
    status_code=204,
    response_class=Response,
    response_model=None,
)
def delete_session(session_id: str, user: User, portal: Portal):
    """Deletes session."""
    portal.index.delete_session(
        require_session_id(session_id), user
    )
    return Response(status_code=204)


@router.delete(
    "/sessions/{session_id}/documents/{document_hash}",
    status_code=204,
    response_class=Response,
    response_model=None,
)
def delete_document(session_id: str, document_hash: str, user: User, portal: Portal):
    """Deletes document."""
    session_id = require_session_id(session_id)
    if not document_hash.isascii() or len(document_hash) != 64 or any(
        character not in "0123456789abcdef" for character in document_hash
    ):
        raise HTTPException(status_code=400, detail="Invalid document ID")
    portal.index.delete_document(session_id, user, document_hash)
    return Response(status_code=204)


@router.get("/sessions/{session_id}/documents/{document_hash}/pages/{page}")
def document_source_page(
    session_id: str,
    document_hash: str,
    page: int,
    user: User,
    portal: Portal,
    response: Response,
) -> dict:
    """Returns extracted text for a requested source page."""
    session_id = require_session_id(session_id)
    if not document_hash.isascii() or len(document_hash) != 64 or any(
        character not in "0123456789abcdef" for character in document_hash
    ):
        raise HTTPException(status_code=400, detail="Invalid document ID")
    response.headers["Cache-Control"] = "no-store"
    return portal.index.document_page(session_id, user, document_hash, page)



async def read_document_batch(files: list[UploadFile], settings: Settings) -> list[tuple[str, bytes]]:
    if not files or len(files) > settings.max_files_per_request:
        raise HTTPException(status_code=400, detail=f"Upload 1–{settings.max_files_per_request} files")
    return [await read_upload_bytes(file, settings) for file in files]


@router.post("/sessions/from-uploads", status_code=202)
async def create_uploaded_knowledge_base(
    user: MeteredUser, portal: Portal, settings: Conf,
    name: Annotated[str, Form(min_length=1, max_length=80)], files: Annotated[list[UploadFile], File()],
) -> Response:
    """Queue a named knowledge base from multiple uploaded files."""
    name = name.strip()
    if not name:
        raise HTTPException(422, "Enter a name for the knowledge base.")
    uploads = await read_document_batch(files, settings)
    size = sum(len(content) for _, content in uploads)
    return submit_job(portal, user, size, "create_uploaded_knowledge_base", "Uploaded knowledge base creation", lambda: {
        "result": portal.create_uploaded_knowledge_base(user, name, uploads),
    })


@router.post("/sessions/{session_id}/documents", response_model=None, responses={202: {"description": "Indexing job queued"}})
async def upload_documents(
    session_id: str,
    user: MeteredUser,
    portal: Portal,
    settings: Conf,
    files: list[UploadFile] = File(...),
) -> dict | Response:
    """Accepts uploaded documents and starts indexing them."""
    require_session_id(session_id)
    portal.warehouse.owned(session_id, user)  # Authorization before processing uploaded bytes.
    with track_operation("upload_documents", "Document upload", file_count=len(files)):
        uploads = await read_document_batch(files, settings)
        size = sum(len(content) for _, content in uploads)
        if size >= settings.background_job_bytes:
            return submit_job(portal, user, size, "upload_documents_job", "Document indexing", lambda: {
                "result": portal.ingest_uploads(session_id, user, uploads),
            })
        return await run_in_threadpool(portal.ingest_uploads, session_id, user, uploads)


@router.post("/sessions/{session_id}/dataset", status_code=202)
def load_dataset(session_id: str, user: MeteredUser, portal: Portal) -> Response:
    """Index files from the server's configured dataset directory."""
    session_id = require_session_id(session_id)
    portal.warehouse.owned(session_id, user)
    return submit_job(portal, user, 0, "load_dataset", "Server dataset indexing", lambda: {
        "result": dict(portal.ingest_dataset(session_id, user), session_id=session_id),
    })


@router.get("/jobs/{job_id}")
def job_status(job_id: str, user: User, portal: Portal, request: Request, response: Response) -> dict:
    """Returns the status or result of an owned background job."""
    response.headers["Cache-Control"] = "no-store"
    job = portal.jobs.get(require_session_id(job_id), user)
    request.state.request_log_details = {"job_status": job["status"]}
    return job


@router.post("/sessions/{session_id}/chat", response_model=ChatResponse)
def chat(session_id: str, data: AskRequest, user: MeteredUser, portal: Portal) -> ChatResponse:
    """Answers a question using the selected knowledge base."""
    with track_operation("document_chat", "Document chat"):
        return portal.chat(require_session_id(session_id), user, data)


@router.post("/sessions/{session_id}/chat/stream")
def stream_document_chat(
    session_id: str, data: AskRequest, user: MeteredUser, portal: Portal,
) -> StreamingResponse:
    """Streams a knowledge-base chat answer as server-sent events."""
    return _chat_event_stream(
        portal.chat_stream(require_session_id(session_id), user, data),
        "document_chat", "Document chat",
    )


@router.post("/chat", response_model=ChatResponse)
def direct_chat(data: AskRequest, user: MeteredUser, portal: Portal) -> ChatResponse:
    """Answers a general chat question without document retrieval."""
    with track_operation("document_chat", "General chat"):
        return portal.direct_chat(data, user)


@router.post("/chat/stream")
def stream_direct_chat(data: AskRequest, user: MeteredUser, portal: Portal) -> StreamingResponse:
    """Streams a general chat answer as server-sent events."""
    return _chat_event_stream(
        portal.direct_chat_stream(data, user),
        "document_chat", "General chat",
    )


@router.get("/chat/history/{conversation_id}")
def general_chat_history(conversation_id: str, user: User, portal: Portal, response: Response) -> dict:
    """Returns saved history for a general conversation."""
    response.headers["Cache-Control"] = "no-store"
    return {"history": portal.general_chat_history(user, require_session_id(conversation_id))}


@router.get("/conversations")
def list_conversations(
    user: User,
    portal: Portal,
    request: Request,
    response: Response,
    session_id: Annotated[str | None, Query(pattern=r"^[a-f0-9]{32}$")] = None,
) -> dict:
    """Lists conversations."""
    response.headers["Cache-Control"] = "no-store"
    conversations = portal.list_conversations(user, session_id)
    request.state.request_log_details = {
        "conversation_count": len(conversations),
        "chat_scope": "knowledge_base" if session_id else "general",
    }
    return {"conversations": conversations}


@router.get("/conversations/{conversation_id}")
def conversation_detail(
    conversation_id: str,
    user: User,
    portal: Portal,
    response: Response,
    session_id: Annotated[str | None, Query(pattern=r"^[a-f0-9]{32}$")] = None,
) -> dict:
    """Returns a saved conversation, optionally scoped to a knowledge base."""
    response.headers["Cache-Control"] = "no-store"
    return {
        "history": portal.get_conversation(
            user, require_session_id(conversation_id), session_id,
        )
    }


@router.put("/conversations/{conversation_id}", status_code=204)
def rename_conversation(
    conversation_id: str, data: ConversationRename, user: User, portal: Portal,
    session_id: Annotated[str | None, Query(pattern=r"^[a-f0-9]{32}$")] = None,
) -> Response:
    portal.conversations.update_conversation(user, require_session_id(conversation_id), session_id, data.title)
    return Response(status_code=204)


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str, user: User, portal: Portal,
    session_id: Annotated[str | None, Query(pattern=r"^[a-f0-9]{32}$")] = None,
) -> Response:
    portal.conversations.update_conversation(user, require_session_id(conversation_id), session_id, None)
    return Response(status_code=204)


@router.post("/analyze", response_model=DocumentAnalysis, responses={202: {"description": "Analysis job queued"}})
async def analyze(
    file: UploadFile, user: MeteredUser, portal: Portal, response: Response,
    custom_instructions: CustomInstructions = "", revision_of: RevisionOf = None,
    background: Annotated[bool, Form()] = False,
) -> DocumentAnalysis | Response:
    """Accepts a document and returns or queues its analysis report."""
    with track_operation("document_analysis", "Document analysis"):
        upload = await read_upload_bytes(file, portal.analysis_settings)
        def run():
            """Runs analysis and saves the result for review."""
            return portal.analyze_upload(user, upload, custom_instructions, revision_of)

        if background or len(upload[1]) >= portal.settings.background_job_bytes:
            return submit_job(portal, user, len(upload[1]), "document_analysis_job", "Document analysis", lambda: document_job_result(run))
        result, review_id = await run_in_threadpool(run)
        response.headers["X-Review-ID"] = review_id
        response.headers["Cache-Control"] = "no-store"
        return result


@router.post("/compare", response_model=CompareResponse, responses={202: {"description": "Comparison job queued"}})
async def compare(
    reference: UploadFile, actual: UploadFile, user: MeteredUser, portal: Portal, response: Response,
    custom_instructions: CustomInstructions = "", revision_of: RevisionOf = None,
    background: Annotated[bool, Form()] = False,
) -> CompareResponse | Response:
    """Accepts two documents and returns or queues their comparison report."""
    with track_operation("document_compare", "Document comparison"):
        reference_upload = await read_upload_bytes(reference, portal.settings)
        actual_upload = await read_upload_bytes(actual, portal.settings)
        def run():
            """Runs comparison and saves the result for review."""
            return portal.compare_upload(user, reference_upload, actual_upload, custom_instructions, revision_of)

        size = len(reference_upload[1]) + len(actual_upload[1])
        if background or size >= portal.settings.background_job_bytes:
            return submit_job(portal, user, size, "document_compare_job", "Document comparison", lambda: document_job_result(run))
        result, review_id = await run_in_threadpool(run)
        response.headers["X-Review-ID"] = review_id
        response.headers["Cache-Control"] = "no-store"
        return result


@router.get("/instructions", response_model=InstructionDefaults)
def instruction_defaults(user: User, portal: Portal, response: Response) -> InstructionDefaults:
    """Returns the user's saved analysis and comparison instructions."""
    response.headers["Cache-Control"] = "no-store"
    return portal.instructions.get(user)


@router.put("/instructions/{workflow}", status_code=204)
def save_instruction_default(
    workflow: DocumentWorkflow, preference: InstructionPreference, user: User, portal: Portal
) -> Response:
    """Saves instruction default."""
    portal.instructions.save(user, workflow, preference.instructions)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@router.get("/reviews/{review_id}", response_model=ResultReview)
def result_review(review_id: str, user: User, portal: Portal, response: Response) -> ResultReview:
    """Returns a saved report's review information."""
    response.headers["Cache-Control"] = "no-store"
    return portal.result_reviews.get(review_id, user)


@router.get("/reports", response_model=SavedReportPage)
def list_reports(
    user: User, portal: Portal, response: Response,
    q: Annotated[str, Query(max_length=200)] = "",
    workflow: DocumentWorkflow | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> SavedReportPage:
    """Lists reports."""
    response.headers["Cache-Control"] = "no-store"
    return portal.result_reviews.list_reports(user, q, workflow, offset, limit)


@router.get("/reports/{review_id}", response_model=SavedReport)
def saved_report(review_id: str, user: User, portal: Portal, response: Response) -> SavedReport:
    """Returns the saved report and its generated result."""
    response.headers["Cache-Control"] = "no-store"
    return portal.result_reviews.get_report(review_id, user)


@router.get("/reports/{review_id}/download")
def download_report(
    review_id: str,
    user: User,
    portal: Portal,
    format: Literal["pdf", "docx"] = Query("pdf"),
) -> Response:
    """Exports an owned report in the requested file format."""
    report = portal.result_reviews.get_report(review_id, user)
    content = export_report(report, format)
    filename = f"{report.workflow}_report_{report.review_id[:8]}.{format}"
    media_type = (
        "application/pdf" if format == "pdf"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": (
                f'attachment; filename="{filename}"; filename*=UTF-8\'\'{quote(filename)}'
            ),
        },
    )


@router.put("/reviews/{review_id}", response_model=ResultReview)
def submit_result_review(
    review_id: str, decision: ReviewDecision, user: User, portal: Portal, response: Response
) -> ResultReview:
    """Saves an approval or change request for a generated report."""
    review = portal.result_reviews.decide(review_id, user, decision)
    response.headers["Cache-Control"] = "no-store"
    logger.info(
        "result_review_saved", workflow=review.workflow, status=review.status,
        message="Saved the user's review decision.",
    )
    return review