import importlib
import io
import json
import sqlite3
import zipfile
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import jwt
import pytest
from fastapi.testclient import TestClient

from app.ai_module.schemas import DocumentAnalysis
from app.config.config import Settings
from app.services import request_limits
from app.services.accounts import _password_hash
from app.utils.custom_logger import DocumentIntelligenceLogger


PASSWORD = "example test passphrase"


@pytest.fixture
def build_app(tmp_path, monkeypatch):
    settings = Settings(storage_dir=tmp_path, groq_api_key="test", huggingface_token="test")
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    main = importlib.import_module("app.main")
    monkeypatch.setattr(main, "DocumentIntelligenceLogger", lambda: DocumentIntelligenceLogger(tmp_path / "logs"))
    return lambda **changes: main.create_app(replace(settings, **changes))


def signup(client, username):
    return client.post("/api/auth/signup", data={"username": username, "password": PASSWORD, "name": username.title()})


@pytest.mark.parametrize("document_chat", [False, True])
def test_chat_rename_and_delete_stay_within_the_owned_history(build_app, monkeypatch, document_chat):
    app = build_app()
    portal = app.state.portal
    monkeypatch.setattr(portal.document_chat, "general_reply", lambda *args, **kwargs: "Reply")
    conversation_id, other_id = "a" * 32, "b" * 32
    with TestClient(app) as alice, TestClient(app) as bob:
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        owner = alice.get("/api/auth/session").json()["account_id"]
        sid = alice.post("/api/sessions").json()["session_id"] if document_chat else None
        scope = {"session_id": sid} if sid else {}
        path = portal.warehouse.path(sid) / "history.json" if sid else portal.warehouse.general_history_path(owner)
        original = {"role": "user", "content": "Original title", "conversation_id": conversation_id}
        other = {"role": "user", "content": "Another chat", "conversation_id": other_id}
        portal.warehouse.write_json(path, [other, original])
        url = f"/api/conversations/{conversation_id}"
        assert bob.put(url, params=scope, json={"title": "Wrong owner"}).status_code == 404
        assert bob.delete(url, params=scope).status_code == 404
        assert alice.put(url, params=scope, json={"title": "   "}).status_code == 422
        assert alice.put(url, params=scope, json={"title": "  Renamed chat  "}).status_code == 204

        chat_url = f"/api/sessions/{sid}/chat" if sid else "/api/chat"
        assert alice.post(chat_url, json={"question": "Follow-up question", "conversation_id": conversation_id}).status_code == 200
        listed = alice.get("/api/conversations", params=scope).json()["conversations"]
        assert [item["title"] for item in listed] == ["Renamed chat", "Another chat"]
        turns = alice.get(url, params=scope).json()["history"]
        assert [turn["content"] for turn in turns] == ["Original title", "Follow-up question", "Reply"]
        assert turns[-1]["conversation_title"] == "Renamed chat"

        assert alice.delete(url, params=scope).status_code == 204
        assert alice.get(url, params=scope).status_code == 404
        assert alice.get("/api/conversations", params=scope).json()["conversations"] == [
            {"conversation_id": other_id, "title": "Another chat", "message_count": 1},
        ]
        if sid:
            assert alice.get(f"/api/sessions/{sid}").status_code == 200


def test_account_settings_are_authenticated_and_theme_is_per_account(build_app):
    app = build_app(requests_per_minute=7, requests_per_day=40, max_background_jobs_per_user=1)
    with TestClient(app) as alice, TestClient(app) as bob:
        assert alice.get("/api/auth/account").status_code == 401
        assert alice.put("/api/auth/account/theme", json={"theme": "light"}).status_code == 401
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        response = alice.get("/api/auth/account")
        assert response.headers["cache-control"] == "no-store"
        settings = response.json()
        assert settings == {
            "profile": {"username": "alice", "name": "Alice", "email": None, "theme": "dark"},
            "account_label": "alice", "plan": "Free",
            "providers": {"chat": "groq", "analysis_and_compare": "groq"},
            "limits": {"requests_per_minute": 7, "requests_per_day": 40, "background_jobs": 1},
        }
        assert alice.put("/api/auth/account/theme", json={"theme": "invalid"}).status_code == 422
        assert alice.put("/api/auth/account/theme", json={"theme": "light"}).status_code == 204
        assert bob.get("/api/auth/account").json()["profile"]["theme"] == "dark"
        assert alice.post("/api/auth/logout").status_code == 204
        assert alice.post("/api/auth/login", data={"username": "alice", "password": PASSWORD}).status_code == 204
        assert alice.get("/api/auth/account").json()["profile"]["theme"] == "light"


def test_password_change_requires_current_password_and_revokes_other_sessions(build_app):
    app = build_app()
    url = "/api/auth/account/password"
    new_password = "different example passphrase"
    credentials = {"username": "alice", "password": PASSWORD}
    with TestClient(app) as alice, TestClient(app) as other:
        assert signup(alice, "alice").status_code == 204
        assert other.post("/api/auth/login", data=credentials).status_code == 204
        assert alice.put(url, data={"current_password": "incorrect passphrase", "new_password": new_password}).status_code == 400
        assert other.get("/api/auth/account").status_code == 200
        valid = {"current_password": PASSWORD, "new_password": new_password}
        assert alice.put(url, data=valid, headers={"Origin": "https://other.example"}).status_code == 403
        assert alice.put(url, data=valid).status_code == 204
        assert alice.get("/api/auth/account").status_code == 200
        assert other.get("/api/auth/account").status_code == 401
        assert other.post("/api/auth/login", data=credentials).status_code == 401
        assert other.post("/api/auth/login", data={**credentials, "password": new_password}).status_code == 204


def test_signup_requires_name_and_accepts_optional_email_and_preserves_existing_login(build_app, tmp_path):
    db_path = tmp_path / "accounts.sqlite3"
    salt = bytes(range(16))
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE accounts (id TEXT PRIMARY KEY, username TEXT UNIQUE, salt BLOB, password_hash BLOB)")
        db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?)", ("account:legacy", "legacy", salt, _password_hash(PASSWORD, salt)))

    with TestClient(build_app()) as client:
        form = {"username": "alice", "password": PASSWORD}
        assert client.post("/api/auth/signup", data=form).status_code == 422
        assert client.post("/api/auth/signup", data={**form, "name": "  "}).status_code == 422
        assert client.post("/api/auth/signup", data={**form, "name": "Alice", "email": "invalid"}).json() == {
            "detail": "Enter a valid email address.",
        }
        response = client.post("/api/auth/signup", data={**form, "email": "alice@EXAMPLE.COM", "name": " Alice Doe "})
        assert response.status_code == 204
        assert signup(client, "bob").status_code == 204
        assert client.post("/api/auth/login", data={**form, "username": "legacy"}).status_code == 204
        assert client.get("/api/auth/session").json()["account_id"] == "account:legacy"

    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT username, email, name FROM accounts ORDER BY username").fetchall() == [
            ("alice", "alice@example.com", "Alice Doe"),
            ("bob", None, "Bob"),
            ("legacy", None, None),
        ]


def test_local_login_logout_and_cross_origin_mutation(build_app):
    with TestClient(build_app()) as client:
        assert client.post("/api/sessions").status_code == 401
        assert client.post("/api/auth/login", data={"username": "alice", "password": "incorrect"}).status_code == 401
        signed_up = signup(client, "alice")
        assert signed_up.status_code == 204
        cookie = signed_up.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert client.get("/api/auth/session").json()["account_id"]
        assert client.put(
            "/api/instructions/analysis", headers={"Origin": "https://other.example"}, json={"instructions": "example"},
        ).status_code == 403
        assert client.post("/api/auth/logout").status_code == 204
        assert client.get("/api/reports").status_code == 401
        assert client.post("/api/auth/login", data={"username": "alice", "password": PASSWORD}).status_code == 204


def test_session_ownership_hides_data_and_rejects_upload_before_processing(build_app):
    app = build_app()
    with TestClient(app) as alice, TestClient(app) as bob:
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        session = alice.post("/api/sessions").json()["session_id"]
        url = f"/api/sessions/{session}"
        assert alice.get(url).status_code == 200
        assert [item["session_id"] for item in alice.get("/api/sessions").json()["sessions"]] == [session]
        assert bob.get("/api/sessions").json()["sessions"] == []
        assert bob.get(url).status_code == 404
        assert bob.get(f"/api/conversations?session_id={session}").status_code == 404
        assert bob.delete(url).status_code == 404
        assert bob.post(f"{url}/documents", files={"files": ("invalid.exe", b"test")}).status_code == 404
        assert alice.get(url).status_code == 200


def test_named_knowledge_bases_are_listed_only_for_their_owner(build_app):
    app = build_app(auth_mode="local")
    with TestClient(app) as client:
        created = client.post("/api/sessions?name=Policy%20Documents")
        assert created.status_code == 201
        session = created.json()
        assert session["name"] == "Policy Documents"
        assert session["documents"] == []
        assert client.get("/api/sessions").json()["sessions"] == [session]
        assert client.post("/api/sessions?name=%20%20").status_code == 422


def test_report_downloads_are_authenticated_and_owner_scoped(build_app):
    app = build_app(auth_mode="sqlite")
    result = DocumentAnalysis(
        title="Policy summary", summary="Important policy details.", keywords=["renewal"],
        language="en", page_count=1, mode="groq",
    )
    with TestClient(app) as alice, TestClient(app) as bob:
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        owner = alice.get("/api/auth/session").json()["account_id"]
        review_id = app.state.portal.result_reviews.create(
            owner, "analysis", [["policy.txt", "a" * 64]], result,
        )

        pdf = alice.get(f"/api/reports/{review_id}/download?format=pdf")
        word = alice.get(f"/api/reports/{review_id}/download?format=docx")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")
        assert pdf.headers["content-type"].startswith("application/pdf")
        assert word.status_code == 200 and word.content.startswith(b"PK")
        assert "attachment" in word.headers["content-disposition"]
        assert bob.get(f"/api/reports/{review_id}/download?format=pdf").status_code == 404
        assert alice.get(f"/api/reports/{review_id}/download?format=exe").status_code == 422


def test_source_page_preview_is_owner_scoped(build_app, tmp_path):
    app = build_app(auth_mode="sqlite", output_dir=tmp_path / "output")
    content = b"The renewal period is twelve months."
    digest = sha256(content).hexdigest()
    with TestClient(app) as alice, TestClient(app) as bob:
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        owner = alice.get("/api/auth/session").json()["account_id"]
        session_id = alice.post("/api/sessions?name=Policy").json()["session_id"]
        portal = app.state.portal
        manifest = portal.warehouse.owned(session_id, owner)
        manifest["documents"] = [{"name": "policy.txt", "sha256": digest, "pages": 1, "chunks": 1}]
        portal.warehouse.save_manifest(manifest)
        parsed = portal.warehouse.path(session_id) / "parsed" / f"policy_{digest[:16]}.json"
        portal.warehouse.write_json(parsed, {
            "session_id": session_id,
            "filename": "policy.txt",
            "sha256": digest,
            "pages": [{"number": 1, "text": "The renewal period is twelve months."}],
        })

        url = f"/api/sessions/{session_id}/documents/{digest}/pages/1"
        preview = alice.get(url)
        assert preview.status_code == 200
        assert preview.json()["text"] == "The renewal period is twelve months."
        assert bob.get(url).status_code == 404
        assert alice.get(f"/api/sessions/{session_id}/documents/{digest}/pages/2").status_code == 404

        legacy = portal.index._legacy_parsed_folder(manifest) / parsed.name
        portal.warehouse.write_json(legacy, portal.warehouse.read_json(parsed))
        parsed.unlink()
        assert alice.get(url).json()["text"] == content.decode()
        assert bob.get(url).status_code == 404

        legacy.unlink()
        source = portal.warehouse.path(session_id) / f"{digest}.txt"
        source.write_bytes(content)
        assert alice.get(url).json()["text"] == content.decode()
        assert bob.get(url).status_code == 404
        source.write_bytes(b"A different document.")
        assert alice.get(url).status_code == 404


def test_valid_jwt_required_for_protected_api(build_app):
    secret = "test-secret-not-used-in-production" * 2
    app = build_app(app_env="production", auth_mode="jwt", jwt_secret=secret)
    settings = app.state.settings
    claims = {"sub": "owner", "iss": settings.jwt_issuer, "aud": settings.jwt_audience, "exp": 4_102_444_800}
    with TestClient(app) as client:
        assert client.get("/api/reports").status_code == 401
        invalid = jwt.encode({**claims, "aud": "wrong"}, secret, algorithm="HS256")
        assert client.get("/api/reports", headers={"Authorization": f"Bearer {invalid}"}).status_code == 401
        valid = jwt.encode(claims, secret, algorithm="HS256")
        assert client.get("/api/reports", headers={"Authorization": f"Bearer {valid}"}).status_code == 200


def test_upload_validation_rejects_invalid_names_formats_and_large_analysis(build_app):
    app = build_app(auth_mode="local", max_analysis_file_mb=1)
    invalid_docx = io.BytesIO()
    with zipfile.ZipFile(invalid_docx, "w") as archive:
        archive.writestr("data.txt", "Not a Word document")
    uploads = [
        (("..\\outside.txt", b"content"), 400),
        (("thing.exe", b"content"), 415),
        (("empty.txt", b""), 400),
        (("broken.pdf", b"Not a PDF"), 422),
        (("broken.docx", invalid_docx.getvalue()), 422),
        (("binary.txt", b"example\x00"), 422),
        (("large.txt", b"x" * (1024 * 1024 + 1)), 413),
    ]
    app.state.portal.analyze = Mock()
    with TestClient(app) as client:
        for upload, status_code in uploads:
            response = client.post("/api/analyze", files={"file": upload})
            assert response.status_code == status_code, response.text
    app.state.portal.analyze.assert_not_called()


def test_rate_and_daily_quota_are_enforced_per_account(build_app, monkeypatch):
    now = [86_400 * 10]
    monkeypatch.setattr(request_limits, "time", lambda: now[0])
    app = build_app(requests_per_minute=2, requests_per_day=3)
    monkeypatch.setattr(app.state.portal.document_chat, "general_reply", lambda *a, **kw: "Hello")
    question = {"question": "Hello"}
    with TestClient(app) as alice, TestClient(app) as bob:
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        assert [alice.post("/api/chat", json=question).status_code for _ in range(2)] == [200, 200]
        limited = alice.post("/api/chat", json=question)
        assert limited.status_code == 429 and limited.headers["retry-after"] == "60"
        assert bob.post("/api/chat", json=question).status_code == 200
        now[0] += 60
        assert alice.post("/api/chat", json=question).status_code == 200
        quota = alice.post("/api/chat", json=question)
        assert quota.status_code == 429 and "Daily" in quota.json()["detail"]
        now[0] += 86400
        assert alice.post("/api/chat", json=question).status_code == 200


def test_chat_stream_endpoint_returns_incremental_events(build_app):
    from langchain_core.runnables import RunnableLambda

    app = build_app(auth_mode="sqlite")
    app.state.portal.document_chat.models._model = RunnableLambda(lambda _: "Hello there.")
    with TestClient(app) as client:
        assert signup(client, "alice").status_code == 204
        response = client.post(
            "/api/chat/stream",
            json={"question": "Hi", "conversation_id": "c" * 32},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[0] == {"type": "delta", "text": "Hello there."}
    assert events[-1]["type"] == "done"
    assert events[-1]["response"]["answer"] == "Hello there."


def test_signin_attempt_limit_applies_per_client(build_app, monkeypatch):
    monkeypatch.setattr(request_limits, "time", lambda: 60)
    with TestClient(build_app(auth_attempts_per_minute=1)) as client:
        form = {"username": "someone", "password": PASSWORD}
        assert client.post("/api/auth/login", data=form).status_code == 401
        limited = client.post("/api/auth/login", data=form)
        assert limited.status_code == 429 and limited.headers["retry-after"] == "60"


def test_preview_dataset_only_indexes_after_named_creation(build_app, tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "policy.txt").write_text("Account policy for dataset indexing.", encoding="utf-8")
    app = build_app(dataset_dir=dataset)
    portal = app.state.portal
    embeddings = Mock()
    embeddings.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    monkeypatch.setattr(portal.index, "embedder", embeddings)

    with TestClient(app) as client:
        assert client.get("/api/dataset/files").status_code == 401
        assert signup(client, "alice").status_code == 204
        before = client.post("/api/sessions", params={"name": "Existing"}).json()

        assert client.get("/api/dataset/files").json() == {"files": ["policy.txt"]}
        assert client.get("/api/sessions").json() == {"sessions": [before]}
        assert not (tmp_path / "chroma").exists()
        embeddings.embed_documents.assert_not_called()
        assert client.post("/api/dataset/knowledge-bases", params={"name": " "}).status_code == 422

        queued = client.post("/api/dataset/knowledge-bases", params={"name": "Policies"})
        assert queued.status_code == 202
        location = queued.headers["Location"]
        job = client.get(location).json()
        deadline = monotonic() + 5
        while job["status"] in {"queued", "running"} and monotonic() < deadline:
            sleep(0.01)
            job = client.get(location).json()

        assert job["status"] == "succeeded", job
        sid = job["result"]["session_id"]
        assert sid != before["session_id"]
        session = client.get(f"/api/sessions/{sid}").json()
        assert session["name"] == "Policies"
        assert [doc["name"] for doc in session["documents"]] == ["policy.txt"]
        assert client.get(f"/api/sessions/{before['session_id']}").json()["documents"] == []
        embeddings.embed_documents.assert_called_once()


def test_named_upload_creates_one_knowledge_base_for_multiple_files(build_app, monkeypatch):
    app = build_app()
    embeddings = Mock()
    embeddings.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    monkeypatch.setattr(app.state.portal.index, "embedder", embeddings)
    url = "/api/sessions/from-uploads"
    files = [
        ("files", ("first.txt", b"First uploaded policy.")),
        ("files", ("second.txt", b"Second uploaded policy.")),
    ]

    with TestClient(app) as client:
        assert client.post(url, data={"name": "Combined"}, files=files).status_code == 401
        assert signup(client, "alice").status_code == 204
        original = client.post("/api/sessions", params={"name": "Existing"}).json()
        assert client.post(url, files=files).status_code == 422
        assert client.get("/api/sessions").json() == {"sessions": [original]}
        embeddings.embed_documents.assert_not_called()

        queued = client.post(url, data={"name": "Combined"}, files=files)
        assert queued.status_code == 202
        location = queued.headers["Location"]
        job = client.get(location).json()
        deadline = monotonic() + 5
        while job["status"] in {"queued", "running"} and monotonic() < deadline:
            sleep(0.01)
            job = client.get(location).json()

        assert job["status"] == "succeeded", job
        sid = job["result"]["session_id"]
        session = client.get(f"/api/sessions/{sid}").json()
        assert session["name"] == "Combined"
        assert [doc["name"] for doc in session["documents"]] == ["first.txt", "second.txt"]
        sessions = {session["name"]: session["documents"] for session in client.get("/api/sessions").json()["sessions"]}
        assert sessions == {"Existing": [], "Combined": session["documents"]}


def test_background_analysis_is_owned_and_limited_per_user(build_app, monkeypatch):
    app = build_app(max_background_jobs_per_user=1)
    started, release = Event(), Event()

    def analyze(document, instructions):
        started.set()
        assert release.wait(5)
        return DocumentAnalysis(title="Report", summary="Done", keywords=[], language="en", page_count=1, mode="groq")

    monkeypatch.setattr(app.state.portal, "analyze", analyze)
    with TestClient(app) as alice, TestClient(app) as bob:
        assert signup(alice, "alice").status_code == 204
        assert signup(bob, "bob").status_code == 204
        files = {"file": ("report.txt", b"A" * 16000)}
        try:
            response = alice.post("/api/analyze", files=files)
            assert response.status_code == 202 and started.wait(2)
            location = response.headers["Location"]
            assert alice.get(location).json()["status"] == "running"
            assert bob.get(location).status_code == 404
            assert alice.post("/api/analyze", files=files).status_code == 429
        finally:
            release.set()
        deadline = monotonic() + 3
        while monotonic() < deadline:
            status = alice.get(location).json()
            if status["status"] == "succeeded":
                break
            sleep(0.01)
        assert status["result"]["summary"] == "Done"
        assert alice.get(f"/api/reports/{status['review_id']}").status_code == 200
