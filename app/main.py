"""ASGI application. Launch: uvicorn app.main:app --host 0.0.0.0 --port 8080"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from html import escape, unescape
from pathlib import Path
from time import perf_counter

import bleach
import markdown
from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.exceptions import OutputParserException
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from structlog import get_logger
from structlog.contextvars import bind_contextvars, reset_contextvars

from app.api.auth_routes import router as auth_router
from app.api.routes import router
from app.services.accounts import AccountStore, LOGIN_COOKIE
from app.config.config import Settings
from app.utils.custom_exception import DocumentIntelligenceError
from app.utils.custom_logger import LOGGER_NAME, DocumentIntelligenceLogger
from app.utils.provider_errors import provider_failure
from app.services.document_workflows import PortalService

UI = Path(__file__).resolve().parent / "ui"
PROJECT_README = UI.parent.parent / "README.md"
logger = get_logger(LOGGER_NAME)
DOCS_TAGS = {
    "a", "blockquote", "br", "code", "del", "div", "em", "h1", "h2", "h3",
    "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "strong", "sub", "sup",
    "table", "tbody", "td", "th", "thead", "tr", "ul",
}
DOCS_ATTRIBUTES = {
    "*": ["class", "id"],
    "a": ["href", "title", "class", "id"],
    "td": ["align"],
    "th": ["align"],
}


def render_docs_toc(headings: list[dict], *, open_root: bool = False) -> str:
    """Render README anchors with a disclosure for each nested group."""
    if not headings:
        return ""
    items = []
    for heading in headings:
        anchor = escape(heading["id"], quote=True)
        title = escape(unescape(heading["name"]), quote=False)
        link = f'<a href="#{anchor}">{title}</a>'
        children = heading["children"]
        if children:
            opened = " open" if open_root and len(headings) == 1 and heading["level"] == 1 else ""
            link = f"<details{opened}><summary>{link}</summary>{render_docs_toc(children)}</details>"
        items.append(f"<li>{link}</li>")
    return "<ul>" + "".join(items) + "</ul>"


def log_failure(event: str, message: str, error: Exception, status_code: int, **details) -> None:
    """Writes a structured log entry for a handled request failure."""
    diagnostics = DocumentIntelligenceError(message, error)
    write = logger.error if status_code >= 500 else logger.warning
    write(event, message=message, status_code=status_code, **diagnostics.log_fields(), **details)


def log_unexpected_failure(error: Exception) -> None:
    """Logs an unexpected error without exposing sensitive details."""
    if isinstance(error, OSError):
        reason = os.strerror(error.errno) if error.errno is not None else "Check disk space and file permissions."
        log_failure(
            "storage_operation_failed",
            f"A system operation failed. {reason}",
            error, 500, errno=error.errno,
        )
        return
    log_failure(
        "unhandled_request_error",
        f"The request stopped because of an unexpected {type(error).__name__}. Check the logged source and traceback.",
        error, 500,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Creates app."""
    try:
        conf = (settings or Settings.from_env()).validate()
        portal = PortalService(conf)
        accounts = AccountStore(conf.storage_root / "accounts.sqlite3") if conf.auth_mode == "sqlite" else None
    except Exception as error:
        with DocumentIntelligenceLogger() as logger_factory:
            logger_factory.get_logger()
            log_failure(
                "app_startup_failed",
                "The app could not start. Check the environment configuration and storage permissions.",
                error, 500,
            )
        raise

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Initializes application services on startup and closes them on shutdown."""
        with DocumentIntelligenceLogger() as logger_factory:
            run_logger = logger_factory.get_logger()
            if accounts is not None:
                try:
                    accounts.initialize()
                except Exception as error:
                    log_failure("account_storage_startup_failed", "Could not initialize the account database.", error, 500)
                    raise
            run_logger.info(
                "app_started",
                message="The document portal is ready to accept requests.",
                chat_provider=conf.chat_provider,
                analysis_provider=conf.llm_provider,
                embedding_provider=conf.embedding_provider,
                vector_backend=conf.vector_backend,
            )
            try:
                yield
            finally:
                await run_in_threadpool(portal.jobs.shutdown)
                run_logger.info("app_stopped", message="The document portal shut down.")

    app = FastAPI(
        title="Document Intelligence Portal V2",
        version="2.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.settings = conf
    app.state.portal = portal
    app.state.accounts = accounts
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(conf.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["X-Review-ID"],
    )
    app.mount("/static", StaticFiles(directory=UI), name="static")
    app.include_router(router)
    app.include_router(auth_router)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serves the public landing page."""
        return FileResponse(UI / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/docs", include_in_schema=False)
    def project_docs() -> HTMLResponse:
        """Serves the project README as the documentation page."""
        renderer = markdown.Markdown(extensions=["fenced_code", "sane_lists", "tables", "toc"])
        rendered_content = renderer.convert(PROJECT_README.read_text(encoding="utf-8"))
        sanitized_content = bleach.clean(
            rendered_content,
            tags=DOCS_TAGS,
            attributes=DOCS_ATTRIBUTES,
            protocols={"http", "https", "mailto"},
            strip=True,
        )
        template = (UI / "docs.html").read_text(encoding="utf-8")
        page = template.replace("<!-- DOCUMENTATION_TOC -->", render_docs_toc(renderer.toc_tokens, open_root=True))
        page = page.replace("<!-- DOCUMENTATION_CONTENT -->", sanitized_content)
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/api-reference", include_in_schema=False)
    def api_reference() -> HTMLResponse:
        """Serves the interactive FastAPI API reference."""
        if app.openapi_url is None:
            raise RuntimeError("The OpenAPI schema is disabled.")
        return get_swagger_ui_html(
            openapi_url=app.openapi_url,
            title=f"{app.title} | API Reference",
        )

    @app.get("/workspace", include_in_schema=False, response_model=None)
    def workspace(request: Request) -> FileResponse | RedirectResponse:
        """Serves the authenticated document workspace."""
        if accounts is not None and accounts.session_owner(request.cookies.get(LOGIN_COOKIE)) is None:
            return RedirectResponse("/login", headers={"Cache-Control": "no-store"})
        return FileResponse(UI / "workspace.html", headers={"Cache-Control": "no-store"})

    @app.get("/login", include_in_schema=False, response_model=None)
    @app.get("/signup", include_in_schema=False, response_model=None)
    def account_page(request: Request) -> FileResponse | RedirectResponse:
        """Serves the login or signup page."""
        if accounts is None or accounts.session_owner(request.cookies.get(LOGIN_COOKIE)):
            return RedirectResponse("/workspace", headers={"Cache-Control": "no-store"})
        return FileResponse(UI / "account.html", headers={"Cache-Control": "no-store"})

    @app.exception_handler(StarletteHTTPException)
    async def log_http_exception(request: Request, exc: StarletteHTTPException):
        """Logs an HTTP error and returns a safe error response."""
        detail = exc.detail if isinstance(exc.detail, str) else "The request could not be completed."
        log_failure("handled_http_error", detail, exc, exc.status_code)
        return await http_exception_handler(request, exc)

    @app.exception_handler(RequestValidationError)
    async def log_validation_error(request: Request, exc: RequestValidationError):
        """Logs request validation failures and returns a safe response."""
        fields = [
            {"field": ".".join(map(str, error["loc"])), "issue": error["type"]}
            for error in exc.errors()
        ]
        logger.warning(
            "request_validation_failed",
            message="The request is missing required data or contains an invalid value.",
            status_code=422, fields=fields,
        )
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(OutputParserException)
    async def handle_invalid_model_output(request: Request, exc: OutputParserException):
        """Handles invalid model output without returning internal details."""
        log_failure(
            "invalid_model_output", "The model response did not match the expected output format.",
            exc, 502,
        )
        return JSONResponse(status_code=502, content={"detail": "The AI returned an invalid response. Please try again."})

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        """Adds a request ID to the request context and response headers."""
        cid = uuid.uuid4().hex[:12]
        started_at = perf_counter()
        context = bind_contextvars(request_id=cid)
        try:
            try:
                origin = request.headers.get("origin")
                expected_origin = f"{request.url.scheme}://{request.url.netloc}"
                if accounts is not None and request.method in ("POST", "PUT", "DELETE") and origin and origin != expected_origin:
                    raise StarletteHTTPException(status_code=403, detail="Use EDIS from the same origin.")
                else:
                    response = await call_next(request)
            except StarletteHTTPException as error:
                response = await log_http_exception(request, error)
            except Exception as error:
                failure = provider_failure(error)
                if failure is None:
                    log_unexpected_failure(error)
                    response = JSONResponse(
                        status_code=500, content={"detail": "Internal server error", "request_id": cid},
                    )
                else:
                    headers = {"Retry-After": failure.retry_after} if failure.retry_after else {}
                    log_failure(
                        "model_provider_request_failed", failure.detail, error, failure.status_code,
                        upstream_status=failure.upstream_status, retry_after=failure.retry_after,
                    )
                    response = JSONResponse(
                        status_code=failure.status_code, content={"detail": failure.detail}, headers=headers,
                    )
            route = request.scope.get("route")
            route_path = getattr(route, "path", None)
            request_path = request.url.path
            # Starlette static mounts may not expose their route on request.scope.
            # Keep the log route stable without recording the concrete asset path.
            if route_path is None and request_path.startswith("/static/"):
                route_path = "/static/{path}"
            method = request.method
            status = response.status_code
            details = getattr(request.state, "request_log_details", {})

            # Default safe description for requests without a specific mapping.
            action = getattr(route, "name", None) or "http_request"
            outcome = "rejected" if status >= 400 else "completed"
            message = (
                "The HTTP request finished with an error."
                if status >= 400
                else "The HTTP request completed."
            )

            if request_path == "/workspace" and status == 307:
                action, outcome = "workspace", "redirected"
                message = "Redirected to sign-in because no browser session is active."

            elif request_path == "/api/auth/session" and status == 200:
                action, outcome = "browser_session", "completed"
                message = (
                    "Confirmed that the browser is signed in."
                    if details.get("browser_session") == "active"
                    else "No active sign-in was found."
                )

            elif request_path == "/api/auth/signup" and status == 204:
                action, outcome = "signup", "completed"
                message = "Created an account and signed in."

            elif request_path == "/api/auth/login" and status == 401:
                action, outcome = "login", "rejected"
                message = "The username or password was incorrect."

            elif request_path == "/static/favicon.svg":
                action = "static_asset"
                if status == 304:
                    outcome = "not_modified"
                    message = "Served a cached copy of the EDIS tab icon."
                else:
                    outcome = "completed"
                    message = "Served the EDIS tab icon."

            elif method == "POST" and route_path == "/api/chat/stream" and status == 200:
                action, outcome = "stream_direct_chat", "stream_opened"
                message = "Opened the reply stream for General Chat."

            elif method == "POST" and route_path == "/api/dataset/knowledge-bases" and status == 202:
                action, outcome = "create_dataset_knowledge_base", "queued"
                message = "Dataset knowledge base creation queued for background processing."

            elif method == "GET" and route_path == "/api/jobs/{job_id}" and status == 200:
                action, outcome = "job_status", "completed"
                message = f"Checked a background job. Its status is {details.get('job_status', 'unknown')}."

            elif method == "GET" and route_path == "/api/conversations" and status == 200:
                action, outcome = "list_conversations", "completed"
                count = details.get("conversation_count", 0)
                scope = details.get("chat_scope", "general")
                scope_label = "General Chat" if scope == "general" else "the selected knowledge base"
                message = f"Loaded {count} saved chat{'s' if count != 1 else ''} from {scope_label}."

            elif method == "PUT" and route_path == "/api/conversations/{conversation_id}" and status == 204:
                action, outcome = "rename_conversation", "completed"
                message = "Renamed the saved chat."

            elif method == "DELETE" and route_path == "/api/conversations/{conversation_id}" and status == 204:
                action, outcome = "delete_conversation", "completed"
                message = "Deleted the saved chat and its messages."

            elif method == "GET" and route_path == "/api/conversations/{conversation_id}" and status == 404:
                action, outcome = "conversation_detail", "rejected"
                message = "The requested item was not found."

            log_request = logger.warning if status >= 400 else logger.info
            log_request(
                "http_request",
                action=action,
                outcome=outcome,
                message=message,
                method=method,
                route=route_path,
                status_code=status,
                duration_ms=round((perf_counter() - started_at) * 1000, 1),
            )
            response.headers["X-Request-ID"] = cid
            response.headers["X-Content-Type-Options"] = "nosniff"
            if request.url.path.startswith("/api/auth/"):
                response.headers["Cache-Control"] = "no-store"
            return response
        finally:
            reset_contextvars(**context)

    return app


app = create_app()