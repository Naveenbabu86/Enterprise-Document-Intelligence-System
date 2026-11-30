"""Describe HTTP outcomes without logging request payloads or private resource IDs."""

from fastapi import Request, Response


# FastAPI route names map to a short action label and its successful outcome.
REQUEST_ACTIONS = {
    "index": ("Home page", "Opened the EDIS home page."),
    "project_docs": ("Documentation", "Opened the EDIS documentation."),
    "api_reference": ("API reference", "Opened the FastAPI reference."),
    "openapi": ("API schema", "Loaded the OpenAPI schema."),
    "workspace": ("Workspace", "Opened the EDIS workspace."),
    "signup": ("Account signup", "Created an account and signed in."),
    "login": ("Sign-in", "Signed in and started a browser session."),
    "logout": ("Sign-out", "Signed out and ended the browser session."),
    "browser_session": ("Browser session check", "Checked the browser sign-in state."),
    "account_settings": ("Account settings", "Loaded account information and configured request limits."),
    "save_theme": ("Theme preference", "Saved the account's workspace theme."),
    "change_password": ("Password change", "Updated the account password and signed out other browser sessions."),
    "health": ("Health check", "Confirmed the EDIS API is responding."),
    "saved_dataset_session": ("Saved dataset lookup", "Checked for an existing knowledge base for the server dataset."),
    "dataset_files": ("Server dataset preview", "Listed the server dataset files for selection."),
    "create_dataset_knowledge_base": ("Knowledge base creation from the server dataset", "Created a knowledge base from the server dataset."),
    "create_uploaded_knowledge_base": ("Knowledge base creation from uploaded files", "Created a knowledge base from the uploaded files."),
    "list_sessions": ("Knowledge base list", "Loaded the available knowledge bases."),
    "create_session": ("Knowledge base creation", "Created a knowledge base."),
    "session_detail": ("Knowledge base details", "Loaded the knowledge base, its documents and saved chat history."),
    "delete_session": ("Knowledge base deletion", "Deleted the selected knowledge base and its indexed documents."),
    "delete_document": ("Indexed document removal", "Removed the selected document from its knowledge base."),
    "document_source_page": ("Source page preview", "Loaded the extracted text for the cited page."),
    "upload_documents": ("Document upload and indexing", "Processed the uploaded documents and updated the knowledge base."),
    "load_dataset": ("Server dataset indexing", "Processed the server dataset for the selected knowledge base."),
    "job_status": ("Background job status", "Checked the status of a background job."),
    "chat": ("Knowledge base chat", "Generated a reply for the knowledge base chat."),
    "stream_document_chat": ("Knowledge base chat stream", "Opened the reply stream for a knowledge base chat."),
    "direct_chat": ("General chat", "Generated a General Chat reply."),
    "stream_direct_chat": ("General Chat stream", "Opened the reply stream for General Chat."),
    "general_chat_history": ("General Chat history", "Loaded the saved messages for General Chat."),
    "list_conversations": ("Chat history list", "Loaded the list of saved chats."),
    "conversation_detail": ("Saved chat", "Opened a saved chat and loaded its messages."),
    "rename_conversation": ("Chat rename", "Renamed the saved chat."),
    "delete_conversation": ("Chat deletion", "Deleted the saved chat and its messages."),
    "analyze": ("Document analysis", "Returned the document analysis and summary."),
    "compare": ("Document comparison", "Returned the document comparison."),
    "instruction_defaults": ("Default custom instructions", "Loaded the saved instructions for Analysis and Compare."),
    "save_instruction_default": ("Default custom instruction update", "Updated the default custom instructions for the requested workflow."),
    "result_review": ("Report review", "Loaded the saved report review."),
    "list_reports": ("Saved report list", "Loaded the saved reports matching the request."),
    "saved_report": ("Saved report", "Opened a saved report."),
    "download_report": ("Report download", "Prepared the requested report download."),
    "submit_result_review": ("Report review decision", "Saved the review decision for the report."),
}

STATIC_ASSETS = {
    "styles.css": "EDIS stylesheet",
    "app.js": "workspace script",
    "workspace-account.js": "workspace account menu script",
    "workspace-account.css": "workspace account menu stylesheet",
    "account.js": "login and signup script",
    "docs.css": "documentation stylesheet",
    "favicon.svg": "EDIS tab icon",
}

REJECTION_REASONS = {
    400: "The request could not be processed. Check the request details.",
    401: "Sign in or check that your session is still valid.",
    403: "The request is not allowed.",
    404: "The requested item was not found or is no longer available.",
    405: "The HTTP method is not supported for this route.",
    409: "The request conflicts with the current state.",
    413: "The upload or request exceeded the size limit.",
    422: "Check the required fields or document format.",
    429: "A request limit or provider quota was reached.",
    502: "An upstream service did not return a usable response.",
    503: "The service is temporarily unavailable.",
    504: "An upstream service did not respond in time.",
}


def request_log_fields(request: Request, response: Response) -> dict:
    """Build a concise action and outcome using route metadata and safe counts."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    action = getattr(route, "name", "unmatched_request")
    label, completed = REQUEST_ACTIONS.get(action, ("HTTP request", "Served the requested endpoint."))
    path = request.url.path
    details = getattr(request.state, "request_log_details", {})
    if action == "account_page":
        label = "Signup page" if route_path == "/signup" else "Sign-in page"
        completed = f"Opened the {label.lower()}."
    if path.startswith("/static/"):
        route_path = "/static/{path}"
        action = "static_asset"
        asset = STATIC_ASSETS.get(path.removeprefix("/static/"), "static asset")
        details = {"asset": asset}
        label = f"Static file ({asset})"
        completed = f"Served the {asset}."

    status = response.status_code
    if status >= 400:
        outcome = "failed" if status >= 500 else "rejected"
        reason = REJECTION_REASONS.get(status, "See the diagnostic event with the same request ID.")
        if status == 401 and action == "login":
            reason = "The username or password was incorrect."
        message = f"{label} {outcome}. {reason}"
    elif status == 202:
        outcome, message = "queued", f"{label} queued for background processing."
    elif status == 304:
        outcome, message = "not_modified", f"{label} has not changed. The browser can use its cached copy."
    elif 300 <= status < 400:
        outcome, message = "redirected", f"{label} redirected the browser."
        if action == "workspace" and response.headers.get("location") == "/login":
            message = "Redirected the workspace request to sign-in because no browser session is active."
        elif action == "account_page" and response.headers.get("location") == "/workspace":
            message = "Redirected the account page request to the workspace."
    else:
        outcome = "stream_opened" if response.headers.get("content-type", "").startswith("text/event-stream") else "completed"
        message = completed
        if action == "list_conversations" and "conversation_count" in details:
            count = details["conversation_count"]
            scope = "the selected knowledge base" if details["chat_scope"] == "knowledge_base" else "General Chat"
            message = f"Loaded {count} saved chat{'s' if count != 1 else ''} from {scope}."
        elif action == "list_sessions" and "knowledge_base_count" in details:
            count = details["knowledge_base_count"]
            message = f"Loaded {count} available knowledge base{'s' if count != 1 else ''}."
        elif action == "dataset_files" and "file_count" in details:
            count = details["file_count"]
            message = f"Listed {count} server dataset file{'s' if count != 1 else ''} for selection."
        elif action == "job_status" and "job_status" in details:
            message = f"Checked a background job. Its status is {details['job_status']}."
        elif action == "browser_session":
            message = {
                "active": "Confirmed that the browser is signed in.",
                "missing": "Checked the browser session. No active sign-in was found.",
                "disabled": "Checked the browser session. Browser accounts are disabled for this deployment.",
            }.get(details.get("browser_session"), completed)

    return {
        "message": message,
        "action": action,
        "outcome": outcome,
        "route": route_path or "unmatched",
        **details,
    }