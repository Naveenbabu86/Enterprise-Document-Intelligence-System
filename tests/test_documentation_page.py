import importlib

import pytest
from fastapi.testclient import TestClient

from app.config.config import Settings
from app.utils.custom_logger import DocumentIntelligenceLogger


@pytest.fixture
def client(tmp_path, monkeypatch):
    settings = Settings(storage_dir=tmp_path, groq_api_key="test", huggingface_token="test")
    main = importlib.import_module("app.main")
    monkeypatch.setattr(
        main,
        "DocumentIntelligenceLogger",
        lambda: DocumentIntelligenceLogger(tmp_path / "logs"),
    )
    with TestClient(main.create_app(settings)) as test_client:
        yield test_client


def test_docs_renders_readme_as_project_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Enterprise Document Intelligence System</h1>" in response.text
    assert "<table>" in response.text
    assert "DOCUMENTATION_TOC" not in response.text
    assert '<details open><summary><a href="#enterprise-document-intelligence-system">' in response.text
    assert '<details><summary><a href="#key-features">Key Features</a></summary>' in response.text
    assert '<a href="#document-chat">Document Chat</a>' in response.text
    assert "API Reference" in response.text
    assert "swagger-ui" not in response.text


def test_api_reference_keeps_swagger_and_openapi_available(client):
    response = client.get("/api-reference")

    assert response.status_code == 200
    assert "swagger-ui" in response.text
    assert client.get("/openapi.json").status_code == 200


def test_docs_sanitizes_readme_html(client, tmp_path, monkeypatch):
    main = importlib.import_module("app.main")
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Safe documentation\n\n<script>alert('unsafe')</script>\n\n"
        "[unsafe](javascript:alert(1))",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "PROJECT_README", readme)

    response = client.get("/docs")

    assert response.status_code == 200
    assert "<script>" not in response.text
    assert 'href="javascript:' not in response.text
