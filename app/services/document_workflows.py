"""Application orchestration, avoiding stateful LLM chains stored in global variables."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from fastapi import HTTPException
from structlog import get_logger

from app.config.config import Settings
from app.ai_module.schemas import AskRequest, ChatResponse, CompareResponse, DocumentAnalysis, DocumentWorkflow
from app.ai_module.document_chat import DocumentChatService
from app.ai_module.document_chat_graph import build_document_chat_graph
from app.ai_module.document_compare import DocumentCompareService
from app.ai_module.document_analysis import DocumentAnalysisService
from app.ai_module.document_ingestion import DocumentIngestionService, ParsedDocument, parse_bytes
from app.ai_module.document_ingestion import make_embedder
from app.utils.model_provider import ModelProvider
from app.utils.custom_logger import LOGGER_NAME
from app.ai_module.retrieval import IndexService
from app.services.document_result_cache import DocumentResultCache
from app.services.background_jobs import BackgroundJobs
from app.services.instruction_defaults import InstructionDefaultsStore
from app.services.request_limits import RequestLimits
from app.services.result_reviews import ResultReviewStore
from app.services.conversations import ConversationService
from app.services.session_storage import SessionManifest, SessionStorage, StoredMessage

logger = get_logger(LOGGER_NAME)


def _document_result_key(
    settings: Settings, user: str, version: int, *documents: tuple[str, str], custom_instructions: str = ""
) -> tuple:
    """Builds a cache key from the workflow, owner, settings, and version."""
    models = {
        "google": (settings.google_chat_model,),
        "groq": (settings.groq_chat_model, *settings.groq_fallback_models),
        "openai": (settings.openai_chat_model,),
    }
    return (
        user, version, settings.llm_provider, models[settings.llm_provider],
        settings.max_upload_mb, settings.max_pages, settings.max_extracted_chars,
        documents,
        sha256(custom_instructions.encode("utf-8")).hexdigest(),
    )


class PortalService:
    """High-level orchestration of application services and workflows."""
    def __init__(self, settings: Settings):
        """Initializes PortalService and stores its dependencies, settings, and runtime state."""
        self.settings = settings
        self.analysis_settings = replace(
            settings,
            max_upload_mb=settings.max_analysis_file_mb,
            max_pages=settings.max_analysis_pages,
            max_extracted_chars=settings.max_analysis_extracted_chars,
        )
        self.warehouse = SessionStorage(settings.storage_root / "sessions")
        self.request_limits = RequestLimits(settings.storage_root / "request_limits.sqlite3", settings)
        self.jobs = BackgroundJobs(settings.max_background_jobs_per_user)
        self.embedder = make_embedder(settings)
        self.index = IndexService(self.warehouse, self.embedder, settings)
        self.models = ModelProvider(settings)
        chat_models = self.models
        if settings.chat_provider != settings.llm_provider:
            chat_models = ModelProvider(settings, provider=settings.chat_provider)
        self.document_chat = DocumentChatService(settings, chat_models)
        self.document_chat_graph = build_document_chat_graph(self.document_chat, self.index)
        self.conversations = ConversationService(
            settings, self.warehouse, self.document_chat, self.document_chat_graph, self.index,
        )
        self.document_ingestion = DocumentIngestionService(settings)
        self.document_analysis = DocumentAnalysisService(settings, self.models)
        self.document_compare = DocumentCompareService(settings, self.document_analysis)
        self.document_results = DocumentResultCache()
        self.result_reviews = ResultReviewStore(settings.storage_root / "result_reviews")
        self.instructions = InstructionDefaultsStore(settings.storage_root / "instruction_defaults")

    def create_session(self, user: str, name: str = "My Knowledge Base") -> dict:
        """Creates session."""
        return self.warehouse.create(user, name)

    def list_knowledge_bases(self, user: str) -> list[dict]:
        """Lists knowledge bases."""
        return self.warehouse.list_owned(user)

    def session_detail(self, sid: str, user: str) -> dict:
        """Returns an owned knowledge base with its documents and chat history."""
        with self.warehouse.lock:
            manifest = self.warehouse.owned(sid, user)
            history = self.conversations.read_document_history(sid)
        return dict(self.warehouse.public_manifest(manifest), history=history)

    def ingest(self, sid: str, user: str, documents: list[ParsedDocument]) -> dict:
        """Indexes parsed documents into an owned knowledge base."""
        return self.index.add(sid, user, documents)

    def ingest_uploads(self, sid: str, user: str, uploads: list[tuple[str, bytes]]) -> dict:
        """Validates uploaded files and indexes their parsed content."""
        result = self.ingest(sid, user, [parse_bytes(name, content, self.settings) for name, content in uploads])
        return dict(result, session_id=sid)

    def ingest_dataset(self, sid: str, user: str) -> dict:
        """Load supported documents from the configured, server-owned dataset folder."""
        self.warehouse.owned(sid, user)
        dataset_key, _ = self.document_ingestion.dataset_snapshot()
        documents, skipped, discovered = self.document_ingestion.load_dataset()
        result = self.index.add(sid, user, documents, dataset_key=dataset_key)
        return dict(
            result,
            discovered_files=discovered,
            processed_files=len(documents),
            skipped_files=skipped,
        )

    def create_dataset_knowledge_base(self, user: str, name: str) -> dict:
        """Build a named knowledge base from the server dataset."""
        return self._create_indexed_knowledge_base(user, name, lambda sid: self.ingest_dataset(sid, user))

    def create_uploaded_knowledge_base(self, user: str, name: str, uploads: list[tuple[str, bytes]]) -> dict:
        """Build a named knowledge base from the selected upload batch."""
        documents = [parse_bytes(filename, content, self.settings) for filename, content in uploads]
        return self._create_indexed_knowledge_base(user, name, lambda sid: self.ingest(sid, user, documents))

    def _create_indexed_knowledge_base(self, user: str, name: str, index_documents: Callable[[str], dict]) -> dict:
        sid = self.create_session(user, name)["session_id"]
        try:
            result = index_documents(sid)
        except Exception:
            try:
                self.index.delete_session(sid, user)
            except Exception as error:
                logger.warning("failed_knowledge_base_cleanup", session_id=sid, error_type=type(error).__name__)
                self.warehouse.delete(sid, user)
            raise
        return dict(result, session_id=sid)

    def saved_dataset_session(self, user: str) -> dict | None:
        """Finds the user's existing indexed server-dataset session."""
        try:
            dataset_key, dataset_documents = self.document_ingestion.dataset_snapshot()
        except HTTPException as error:
            if error.status_code in (400, 404):
                return None
            raise

        matches: list[SessionManifest] = []
        for folder in self.warehouse.root.iterdir():
            if not folder.is_dir():
                continue
            try:
                manifest = self.warehouse.owned(folder.name, user)
            except HTTPException as error:
                if error.status_code in (400, 404):
                    continue
                raise
            except OSError:
                continue
            indexed = {(doc["name"], doc["sha256"]) for doc in manifest["documents"]}
            if "dataset_key" in manifest:
                if manifest["dataset_key"] != dataset_key or not indexed <= dataset_documents:
                    continue
            elif not indexed or indexed != dataset_documents:
                continue
            matches.append(manifest)

        for manifest in sorted(matches, key=lambda item: item["created_at"], reverse=True):
            sid = manifest["session_id"]
            with self.warehouse.index_locks.hold(sid):
                if self.index.has_saved_index(sid, manifest):
                    return self.session_detail(sid, user)
        return None

    def general_chat_history(self, user: str, conversation_id: str) -> list[StoredMessage]:
        """Returns the owner's saved general-chat history."""
        return self.conversations.general_chat_history(user, conversation_id)

    def list_conversations(self, user: str, sid: str | None = None) -> list[dict]:
        """Lists conversations."""
        return self.conversations.list_conversations(user, sid)

    def get_conversation(
        self, user: str, conversation_id: str, sid: str | None = None,
    ) -> list[StoredMessage]:
        """Returns one saved conversation, optionally limited to a knowledge base."""
        return self.conversations.get_conversation(user, conversation_id, sid)

    def direct_chat(self, data: AskRequest, user: str | None = None) -> ChatResponse:
        """Answers a general chat question without document retrieval."""
        return self.conversations.direct_chat(data, user)

    def chat(self, sid: str, user: str, data: AskRequest) -> ChatResponse:
        """Answers a question using documents in the selected knowledge base."""
        return self.conversations.chat(sid, user, data)

    def direct_chat_stream(self, data: AskRequest, user: str) -> Iterator[dict]:
        """Streams a general chat answer."""
        return self.conversations.direct_chat_stream(data, user)

    def chat_stream(self, sid: str, user: str, data: AskRequest) -> Iterator[dict]:
        """Streams an answer grounded in the selected knowledge base."""
        return self.conversations.chat_stream(sid, user, data)

    def analyze(self, doc: ParsedDocument, custom_instructions: str = ""):
        """Runs the document analysis workflow."""
        return self.document_analysis.analyze(doc, custom_instructions)

    def compare(self, ref: ParsedDocument, updated: ParsedDocument, custom_instructions: str = ""):
        """Runs the document comparison workflow."""
        return self.document_compare.compare(ref, updated, custom_instructions)

    def _revision_instructions(
        self, user: str, workflow: DocumentWorkflow, source_files: list[list[str]], review_id: str, instructions: str,
    ) -> str:
        """Combines saved feedback and user instructions for a report revision."""
        note = self.result_reviews.revision_note(review_id, user, workflow, source_files)
        if not instructions:
            return note
        return f"Original preferences:\n{instructions}\n\nLatest review instructions (take priority):\n{note}"

    def analyze_upload(
        self, user: str, upload: tuple[str, bytes], instructions: str, revision_of: str | None = None,
    ) -> tuple[DocumentAnalysis, str]:
        """Analyzes an uploaded document and saves the report for review."""
        name, content = upload
        instructions = instructions.strip()
        settings = self.analysis_settings
        digest = sha256(content).hexdigest()
        source_files = [[name, digest]]

        def generate(preferences: str) -> DocumentAnalysis:
            """Parses the uploaded file and creates its analysis result."""
            return self.analyze(parse_bytes(name, content, settings), preferences)

        if revision_of is not None:
            result = generate(self._revision_instructions(user, "analysis", source_files, revision_of, instructions))
        else:
            key = _document_result_key(settings, user, 1, (name, digest), custom_instructions=instructions)
            result = self.document_results.resolve(
                "document_analysis", key, DocumentAnalysis, lambda: generate(instructions),
            )
        return result, self.result_reviews.create(user, "analysis", source_files, result, revision_of)

    def compare_upload(
        self, user: str, reference: tuple[str, bytes], actual: tuple[str, bytes], instructions: str,
        revision_of: str | None = None,
    ) -> tuple[CompareResponse, str]:
        """Compares two uploaded documents and saves the report for review."""
        instructions = instructions.strip()
        source_files = [[name, sha256(content).hexdigest()] for name, content in (reference, actual)]

        def generate(preferences: str) -> CompareResponse:
            """Parses both uploaded files and creates their comparison result."""
            return self.compare(parse_bytes(*reference, self.settings), parse_bytes(*actual, self.settings), preferences)

        if revision_of is not None:
            result = generate(self._revision_instructions(user, "compare", source_files, revision_of, instructions))
        else:
            key = _document_result_key(
                self.settings, user, 1, *((Path(name).suffix.lower(), digest) for name, digest in source_files),
                custom_instructions=instructions,
            )
            result = self.document_results.resolve(
                "document_compare", key, CompareResponse, lambda: generate(instructions),
            )
        return result, self.result_reviews.create(user, "compare", source_files, result, revision_of)
