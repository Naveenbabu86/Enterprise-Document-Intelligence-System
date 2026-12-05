"""Independent SQLite FTS5 index for a single knowledge base."""
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from app.services.session_storage import IndexedDocument

TERMS = re.compile(r"[^\W_]+")
STOP_WORDS = frozenset(
    "a an and are as at be by can did do does for from how i in is it me of on or please "
    "s should tell that the their this to was were what when where which who will with would you".split()
)


class LexicalIndex:
    def __init__(self, folder: Path):
        self.path = folder / "lexical.sqlite3"

    def sync(self, documents: list[IndexedDocument], load_chunks: Callable[[IndexedDocument], list[dict]]) -> None:
        """Reconcile this derived index with the document manifest in one SQLite transaction."""
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise OSError("Invalid lexical index path")
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA secure_delete = ON")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS indexed_documents (sha256 TEXT PRIMARY KEY, chunks INTEGER NOT NULL)"
            )
            connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5("
                "text, chunk_id UNINDEXED, sha256 UNINDEXED, document UNINDEXED, page UNINDEXED)"
            )
            connection.execute("BEGIN IMMEDIATE")
            indexed = dict(connection.execute("SELECT sha256, chunks FROM indexed_documents"))
            expected = {doc["sha256"]: doc["chunks"] for doc in documents}
            for digest, count in indexed.items():
                if expected.get(digest) != count:
                    connection.execute("DELETE FROM chunks WHERE sha256 = ?", (digest,))
                    connection.execute("DELETE FROM indexed_documents WHERE sha256 = ?", (digest,))
            for document in documents:
                digest, count = document["sha256"], document["chunks"]
                if indexed.get(digest) == count:
                    continue
                chunks = load_chunks(document)
                if len(chunks) != count:
                    raise ValueError("Stored chunks do not match the document manifest")
                connection.executemany(
                    "INSERT INTO chunks(text, chunk_id, sha256, document, page) VALUES (?, ?, ?, ?, ?)",
                    [(chunk["text"], chunk["chunk_id"], digest, document["name"], chunk["page"]) for chunk in chunks],
                )
                connection.execute("INSERT INTO indexed_documents VALUES (?, ?)", (digest, count))

    def search(self, question: str, limit: int) -> list[dict]:
        """Run BM25 on meaningful query terms in the current knowledge base."""
        terms = dict.fromkeys(word for word in TERMS.findall(question.casefold()) if word not in STOP_WORDS)
        expression = " OR ".join(f'"{word}"' for word in list(terms)[:64])
        if not expression:
            return []
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT chunk_id, sha256, document, page, text FROM chunks "
                "WHERE chunks MATCH ? ORDER BY bm25(chunks), chunk_id LIMIT ?",
                (expression, limit),
            )
            return [dict(row) for row in rows]


def reciprocal_rank_fusion(*rankings: list[dict]) -> list[dict]:
    """Merge independent rankings, counting each chunk once per ranking."""
    candidates = {}
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, passage in enumerate(ranking, start=1):
            chunk_id = passage["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            candidates.setdefault(chunk_id, passage)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
    return [
        {**candidates[chunk_id], "score": scores[chunk_id]}
        for chunk_id in sorted(scores, key=scores.__getitem__, reverse=True)
    ]