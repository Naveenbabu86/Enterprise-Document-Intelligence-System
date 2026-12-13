from hashlib import sha256
from datetime import datetime
from unittest.mock import patch

import chromadb
import pytest
from chromadb.api.models.Collection import Collection
from fastapi import HTTPException

from app.ai_module.document_ingestion import Page, ParsedDocument
from app.ai_module.reranking import CohereReranker
from app.ai_module.schemas import AskRequest
from app.config.config import Settings
from app.services.document_workflows import PortalService


class TestEmbeddings:
    __test__ = False

    def __init__(self, size=2):
        self.size = size

    def embed_query(self, text):
        return [1.0] * self.size

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def index(tmp_path, monkeypatch):
    settings = Settings(storage_dir=tmp_path / "storage", output_dir=tmp_path / "output", retrieval_reranker="none")
    portal = PortalService(settings)
    store = portal.warehouse
    sid = portal.create_session("owner")["session_id"]
    chroma = chromadb.EphemeralClient(chromadb.Settings(anonymized_telemetry=False))
    monkeypatch.setattr(portal.index, "_client", lambda: chroma)
    monkeypatch.setattr(chroma, "get_max_batch_size", lambda: 1)
    monkeypatch.setattr(portal.index, "embedder", TestEmbeddings())
    try:
        yield portal, store, sid, chroma
    finally:
        if store.path(sid).exists():
            portal.index.delete_session(sid, "owner")


def test_failed_first_ingestion_does_not_publish_and_can_rebuild_with_new_embeddings(index):
    portal, store, sid, _ = index
    doc = ParsedDocument("two_pages.txt", b"First and second pages", [Page(1, "First page"), Page(2, "Second page")])
    upsert = Collection.upsert

    def fail_second_page(collection, **kwargs):
        if kwargs["metadatas"][0]["page"] == 2:
            raise RuntimeError("Interrupted batch")
        return upsert(collection, **kwargs)

    with patch.object(Collection, "upsert", fail_second_page):
        with pytest.raises(RuntimeError, match="Interrupted batch"):
            portal.index.add(sid, "owner", [doc], dataset_key="dataset-a")
    assert store.owned(sid, "owner")["documents"] == []
    assert "dataset_key" not in store.owned(sid, "owner")
    assert not list(store.path(sid).glob("*.txt"))

    portal.index.embedder = TestEmbeddings(size=3)
    assert portal.index.add(sid, "owner", [doc], dataset_key="dataset-a")["added_chunks"] == 2
    manifest = store.owned(sid, "owner")
    assert manifest["dataset_key"] == "dataset-a"
    assert len(manifest["documents"]) == 1
    assert portal.index.has_saved_index(sid, manifest)
    assert len(portal.index.search(sid, "owner", "query")) == 2


def test_partial_update_leaves_existing_index_searchable_and_retry_safe(index):
    portal, store, sid, chroma = index
    original = ParsedDocument("old.txt", b"Existing document", [Page(1, "Existing document")])
    upload = ParsedDocument("new.txt", b"New document", [Page(1, "New page"), Page(2, "Another new page")])
    portal.ingest(sid, "owner", [original])
    manifest = store.owned(sid, "owner")
    upsert = Collection.upsert

    def fail_second_page(collection, **kwargs):
        if kwargs["metadatas"][0]["page"] == 2:
            raise RuntimeError("Interrupted update")
        return upsert(collection, **kwargs)

    with patch.object(Collection, "upsert", fail_second_page):
        with pytest.raises(RuntimeError, match="Interrupted update"):
            portal.ingest(sid, "owner", [upload])
    assert store.owned(sid, "owner") == manifest
    assert [hit["document"] for hit in portal.index.search(sid, "owner", "query")] == ["old.txt"]
    assert portal.ingest(sid, "owner", [upload])["added_chunks"] == 2
    assert portal.ingest(sid, "owner", [upload])["skipped_duplicates"] == 1

    manifest = store.owned(sid, "owner")
    assert portal.index.has_saved_index(sid, manifest)
    collection = chroma.get_collection(portal.index._collection_name(sid), embedding_function=None)
    collection.delete(where={"sha256": manifest["documents"][0]["sha256"]})
    assert not portal.index.has_saved_index(sid, manifest)


def test_dataset_load_publishes_a_reusable_index_for_the_owner(index, monkeypatch):
    portal, store, sid, _ = index
    doc = ParsedDocument("dataset.txt", b"Dataset document", [Page(1, "Dataset document")])
    snapshot = ("dataset-a", {(doc.filename, sha256(doc.content).hexdigest())})
    monkeypatch.setattr(portal.document_ingestion, "dataset_snapshot", lambda: snapshot)
    monkeypatch.setattr(portal.document_ingestion, "load_dataset", lambda: ([doc], [], 1))

    assert portal.ingest_dataset(sid, "owner")["added_documents"] == 1
    assert store.owned(sid, "owner")["dataset_key"] == "dataset-a"
    assert portal.saved_dataset_session("owner")["session_id"] == sid
    assert portal.saved_dataset_session("another-user") is None


def test_session_deletion_removes_current_and_owned_legacy_parsed_copies(index):
    portal, store, sid, _ = index
    doc = ParsedDocument("report.txt", b"Document content", [Page(1, "Document content")])
    portal.ingest(sid, "owner", [doc])
    folder = store.path(sid) / "parsed"
    parsed, = folder.glob("*.json")
    assert store.read_json(parsed)["session_id"] == sid

    timestamp = datetime.fromisoformat(store.owned(sid, "owner")["created_at"]).astimezone()
    legacy = portal.settings.output_dir / timestamp.strftime("%Y-%m-%d_%H-%M-%S_%f")
    store.write_json(legacy / "previous.json", {"session_id": sid})
    store.write_json(legacy / "unrelated.json", {"session_id": "someone else"})
    portal.index.delete_session(sid, "owner")
    assert not parsed.exists()
    assert not (legacy / "previous.json").exists()
    assert (legacy / "unrelated.json").exists()


def test_individual_document_deletion_removes_only_its_index_and_files(index):
    portal, store, sid, chroma = index
    first = ParsedDocument("first.txt", b"First document", [Page(1, "First document")])
    second = ParsedDocument("second.txt", b"Second document", [Page(1, "Second document")])
    portal.ingest(sid, "owner", [first, second])
    manifest = store.owned(sid, "owner")
    first_record = next(item for item in manifest["documents"] if item["name"] == "first.txt")
    source_path = store.path(sid) / f"{first_record['sha256']}.txt"
    parsed_path = (
        store.path(sid) / "parsed" /
        f"first_{first_record['sha256'][:16]}.json"
    )
    assert source_path.exists() and parsed_path.exists()

    portal.index.delete_document(sid, "owner", first_record["sha256"])

    remaining = store.owned(sid, "owner")["documents"]
    assert [item["name"] for item in remaining] == ["second.txt"]
    assert not source_path.exists() and not parsed_path.exists()
    collection = chroma.get_collection(portal.index._collection_name(sid), embedding_function=None)
    assert collection.get(where={"sha256": first_record["sha256"]})["ids"] == []
    assert collection.get(where={"sha256": remaining[0]["sha256"]})["ids"]
    with patch.object(portal.index, "_search_chroma", return_value=[]):
        assert portal.index.search(sid, "owner", "first") == []
        assert [hit["document"] for hit in portal.index.search(sid, "owner", "second")] == ["second.txt"]


def test_hybrid_retrieval_fuses_independent_rankings_before_reranking(index):
    portal, _, sid, _ = index
    passages = ["Background material", "Circular ABC-123 deadline", "Circular ABC-123", "Unrelated passage"]
    doc = ParsedDocument("report.txt", b"Document content", [
        Page(number, text) for number, text in enumerate(passages, start=1)
    ])
    portal.ingest(sid, "owner", [doc])
    digest = sha256(doc.content).hexdigest()
    result = {
        "ids": [[f"{digest}:{page}:{page - 1}" for page in range(1, 5)]],
        "documents": [passages],
        "metadatas": [[{"document": "report.txt", "page": page, "sha256": digest} for page in range(1, 5)]],
        "distances": [[0.22, 0.26, 0.90, 0.95]],
    }
    class Reranker:
        def score(self, question, candidates):
            assert question == "ABC-123 deadline"
            assert candidates == [passages[1], passages[0], passages[2]]
            return [0.7, 0.01, 0.9]

    portal.index.reranker = Reranker()
    with patch.object(Collection, "query", return_value=result) as query:
        hits = portal.index.search(sid, "owner", "ABC-123 deadline", k=3)
    assert [hit["page"] for hit in hits] == [3, 2]
    assert [hit["sha256"] for hit in hits] == [digest, digest]
    assert query.call_args.kwargs["n_results"] == 20


@pytest.mark.parametrize("remove_parsed", [False, True])
def test_keyword_index_backfills_existing_sessions(index, remove_parsed):
    portal, store, sid, _ = index
    doc = ParsedDocument("report.txt", b"Document content", [Page(1, "Circular FIN-2025-37")])
    portal.ingest(sid, "owner", [doc])
    folder = store.path(sid)
    lexical = folder / "lexical.sqlite3"
    lexical.unlink()
    if remove_parsed:
        for path in (folder / "parsed").glob("*.json"):
            path.unlink()

    with patch.object(portal.index, "_search_chroma", return_value=[]):
        hits = portal.index.search(sid, "owner", "FIN-2025-37")
    assert lexical.exists()
    assert [hit["document"] for hit in hits] == ["report.txt"]


def test_keyword_index_recovers_after_manifest_publish_failure(index):
    portal, store, sid, _ = index
    old = ParsedDocument("old.txt", b"Existing", [Page(1, "Existing")])
    new = ParsedDocument("new.txt", b"New", [Page(1, "FIN-2025-37")])
    portal.ingest(sid, "owner", [old])
    with patch.object(store, "save_manifest", side_effect=OSError("Write interrupted")):
        with pytest.raises(OSError, match="Write interrupted"):
            portal.ingest(sid, "owner", [new])

    with patch.object(portal.index, "_search_chroma", return_value=[]):
        assert portal.index.search(sid, "owner", "FIN-2025-37") == []
        portal.ingest(sid, "owner", [new])
        assert [hit["document"] for hit in portal.index.search(sid, "owner", "FIN-2025-37")] == ["new.txt"]


def test_reranker_failure_uses_fusion_and_retries_without_caching_fallback(index):
    portal, _, sid, _ = index
    service = portal.index
    portal.ingest(sid, "owner", [ParsedDocument("policy.txt", b"Policy", [Page(1, "Policy")])])
    with patch.object(service, "reranker") as reranker:
        reranker.score.side_effect = [RuntimeError("Reranker unavailable"), [0.01]]
        assert service.search(sid, "owner", "Policy")[0]["document"] == "policy.txt"
        assert service.search(sid, "owner", "Policy")
        assert reranker.score.call_count == 1
        service._retry_reranker_at = 0
        assert service.search(sid, "owner", "Policy") == []
        assert reranker.score.call_count == 2


def test_cohere_reranker_restores_the_candidate_order():
    with patch("app.ai_module.reranking.httpx.post") as post:
        post.return_value.json.return_value = {"results": [
            {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4},
        ]}
        scores = CohereReranker("test-model", "test-key", 10).score("question", ["first", "second"])
        post.return_value.raise_for_status.assert_called_once()
    assert scores == [0.4, 0.9]


def test_retrieval_cache_reuses_hits_and_invalidates_on_knowledge_base_changes(index):
    portal, _, sid, _ = index
    service = portal.index
    first = ParsedDocument("first.txt", b"First policy", [Page(1, "First policy")])
    second = ParsedDocument("second.txt", b"Second policy", [Page(1, "Second policy")])
    other_id = portal.create_session("another-owner")["session_id"]
    try:
        service.add(sid, "owner", [first])
        service.add(other_id, "another-owner", [second])
        with patch.object(service, "_search_chroma", wraps=service._search_chroma) as search:
            initial = service.search(sid, "owner", "Policy")
            assert initial[0]["document"] == "first.txt"
            initial[0]["document"] = "changed by caller"
            assert service.search(sid, "owner", "Policy")[0]["document"] == "first.txt"
            assert search.call_count == 1

            with (
                patch.object(portal.document_chat, "general_reply", return_value=None),
                patch.object(portal.document_chat, "answer", side_effect=[("First reply", []), ("Second reply", [])]),
            ):
                first_reply = portal.chat(sid, "owner", AskRequest(question="Policy", conversation_id="a" * 32))
                second_reply = portal.chat(sid, "owner", AskRequest(question="Policy", conversation_id="b" * 32))
            assert (first_reply.answer, second_reply.answer) == ("First reply", "Second reply")
            assert search.call_count == 1

            with pytest.raises(HTTPException) as forbidden:
                service.search(sid, "another-owner", "Policy")
            assert forbidden.value.status_code == 404
            assert search.call_count == 1
            assert service.search(other_id, "another-owner", "Policy")[0]["document"] == "second.txt"
            assert search.call_count == 2

            service.add(sid, "owner", [second])
            assert {hit["document"] for hit in service.search(sid, "owner", "Policy")} == {"first.txt", "second.txt"}
            assert search.call_count == 3
            service.delete_document(sid, "owner", sha256(second.content).hexdigest())
            assert [hit["document"] for hit in service.search(sid, "owner", "Policy")] == ["first.txt"]
            assert search.call_count == 4
            assert service.search(other_id, "another-owner", "Policy")[0]["document"] == "second.txt"
            assert search.call_count == 4
    finally:
        service.delete_session(other_id, "another-owner")
