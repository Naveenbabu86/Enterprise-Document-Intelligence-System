import importlib
import json

import httpx
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from openai import RateLimitError

from app.config.config import Settings
from app.utils.custom_logger import DocumentIntelligenceLogger


def test_console_progress_and_structured_failure_details(tmp_path, monkeypatch, capsys):
    settings = Settings(
        auth_mode="local", storage_dir=tmp_path / "storage",
        groq_api_key="test-key", huggingface_token="test-token",
    )
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    main = importlib.import_module("app.main")
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(main, "DocumentIntelligenceLogger", lambda: DocumentIntelligenceLogger(log_dir))
    app = main.create_app(settings)
    sensitive_value = "private provider payload"

    def fail_with_internal_error(_document, _custom_instructions):
        raise RuntimeError(sensitive_value)

    def fail_with_quota_error(_document, _custom_instructions):
        response = httpx.Response(
            429, request=httpx.Request("POST", "https://example.test/"),
        )
        raise RateLimitError(sensitive_value, response=response, body={"code": "insufficient_quota"})

    file = {"file": ("test.txt", b"Sample text", "text/plain")}
    failing_file = {"file": ("failure.txt", b"Another document", "text/plain")}
    with TestClient(app) as client:
        model = RunnableLambda(lambda _: json.dumps({
            "title": "Test document", "summary": "Example summary", "keywords": [], "language": "en",
        }))
        monkeypatch.setattr(app.state.portal.document_analysis, "analysis_model", lambda: model)
        success = client.post("/api/analyze", files=file)
        invalid_pdf = client.post("/api/analyze", files={"file": ("test.pdf", b"broken", "application/pdf")})
        validation = client.post("/api/analyze")
        monkeypatch.setattr(app.state.portal, "analyze", fail_with_internal_error)
        cached = client.post("/api/analyze", files=file)
        unexpected = client.post("/api/analyze", files=failing_file)
        monkeypatch.setattr(app.state.portal, "analyze", fail_with_quota_error)
        limited = client.post("/api/analyze", files=failing_file)

    assert [invalid_pdf.status_code, validation.status_code, unexpected.status_code, limited.status_code] == [
        422, 422, 500, 429,
    ]
    assert success.status_code == 200
    assert cached.status_code == 200
    assert cached.json() == success.json()
    assert sensitive_value not in unexpected.text
    console = capsys.readouterr().err
    assert "Document analysis started." in console
    assert "The document fits in one request. Generating its summary." in console
    assert "Document analysis finished successfully." in console
    assert "The file does not have a valid PDF header." in console
    assert "The model provider quota is exhausted." in console
    assert sensitive_value not in console
    console_records = [json.loads(line) for line in console.splitlines()]

    log_file, = log_dir.glob("*.jsonl")
    raw_log = log_file.read_text(encoding="utf-8")
    assert sensitive_value not in raw_log
    records = [json.loads(line) for line in raw_log.splitlines()]
    assert console_records == records
    for event, response in (
        ("cache_hit", cached),
        ("handled_http_error", invalid_pdf),
        ("request_validation_failed", validation),
        ("unhandled_request_error", unexpected),
        ("model_provider_request_failed", limited),
    ):
        entry = next(record for record in records if record["event"] == event)
        assert entry["request_id"] == response.headers["X-Request-ID"]
    internal = next(record for record in records if record["event"] == "unhandled_request_error")
    assert internal["source"].startswith("test_request_logging.py:")
    assert internal["traceback_frames"][-1]["function"] == "fail_with_internal_error"


def test_request_messages_describe_the_action_and_keep_private_values_out(tmp_path, monkeypatch, capsys):
    settings = Settings(
        storage_dir=tmp_path / "storage", groq_api_key="test-key", huggingface_token="test-token",
    )
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    main = importlib.import_module("app.main")
    monkeypatch.setattr(main, "DocumentIntelligenceLogger", lambda: DocumentIntelligenceLogger(tmp_path / "logs"))
    app = main.create_app(settings)
    monkeypatch.setattr(app.state.portal.document_chat, "general_reply", lambda *args, **kwargs: "Test reply")
    monkeypatch.setattr(app.state.portal.document_chat, "general_reply_events", lambda *args: iter([
        {"type": "route", "answer": "Test streamed reply"},
    ]))
    monkeypatch.setattr(app.state.portal, "create_dataset_knowledge_base", lambda *args: {"added_documents": 1})
    credentials = {"username": "private_user", "password": "unique private password"}
    conversation = "f" * 32

    with TestClient(app, follow_redirects=False) as client:
        redirect = client.get("/workspace")
        anonymous = client.get("/api/auth/session")
        signup = client.post("/api/auth/signup", data={**credentials, "name": "Private Name"})
        signed_in = client.get("/api/auth/session")
        icon = client.get("/static/favicon.svg")
        cached_icon = client.get("/static/favicon.svg", headers={"If-None-Match": icon.headers["ETag"]})
        client.post("/api/chat", json={"question": "Private question", "conversation_id": conversation})
        stream = client.post("/api/chat/stream", json={"question": "Private question"})
        queued = client.post("/api/dataset/knowledge-bases", params={"name": "Private dataset label"})
        job = client.get(queued.headers["Location"])
        listed = client.get("/api/conversations")
        path = f"/api/conversations/{conversation}"
        rename = client.put(path, json={"title": "Private chat title"})
        delete = client.delete(path)
        missing = client.get(path)
        bad_login = client.post("/api/auth/login", data={**credentials, "password": "different wrong password"})
        assert [r.status_code for r in (redirect, signup, icon, cached_icon, listed, rename, delete, missing, bad_login)] == [
            307, 204, 200, 304, 200, 204, 204, 404, 401,
        ]

    console = capsys.readouterr().err
    for private in (*credentials.values(), conversation, "Private Name", "Private question", "Private chat title"):
        assert private not in console
    records = [json.loads(line) for line in console.splitlines()]
    requests = {entry["request_id"]: entry for entry in records if entry["event"] == "http_request"}
    for response, action, outcome, fragment in (
        (redirect, "workspace", "redirected", "to sign-in because no browser session is active"),
        (anonymous, "browser_session", "completed", "No active sign-in was found."),
        (signup, "signup", "completed", "Created an account and signed in."),
        (signed_in, "browser_session", "completed", "Confirmed that the browser is signed in."),
        (icon, "static_asset", "completed", "Served the EDIS tab icon."),
        (cached_icon, "static_asset", "not_modified", "cached copy"),
        (stream, "stream_direct_chat", "stream_opened", "Opened the reply stream for General Chat."),
        (queued, "create_dataset_knowledge_base", "queued", "queued for background processing."),
        (job, "job_status", "completed", "Checked a background job. Its status is"),
        (listed, "list_conversations", "completed", "Loaded 1 saved chat from General Chat."),
        (rename, "rename_conversation", "completed", "Renamed the saved chat."),
        (delete, "delete_conversation", "completed", "Deleted the saved chat and its messages."),
        (missing, "conversation_detail", "rejected", "requested item was not found"),
        (bad_login, "login", "rejected", "The username or password was incorrect."),
    ):
        entry = requests[response.headers["X-Request-ID"]]
        assert (entry["action"], entry["outcome"]) == (action, outcome)
        assert fragment in entry["message"]
    assert requests[icon.headers["X-Request-ID"]]["route"] == "/static/{path}"
