"""Per-session file storage, access checks, atomic JSON and vector writes.

Local filesystem is intentionally single-instance. Use object storage + DB for multi-replica production.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Literal
from weakref import WeakValueDictionary

from fastapi import HTTPException
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import NotRequired, TypedDict

from app.security import require_session_id


def utc_now() -> str:
    """Returns the current time in UTC using an ISO-formatted value."""
    return datetime.now(timezone.utc).isoformat()


class IndexedDocument(TypedDict):
    """Metadata for a document registered in an index."""
    __pydantic_config__ = ConfigDict(extra="allow")

    name: str
    sha256: str
    pages: int
    chunks: int


class SessionManifest(TypedDict):
    """Session owner, documents, index profile, and timestamps."""
    __pydantic_config__ = ConfigDict(extra="allow")

    session_id: str
    owner: str
    created_at: str
    documents: list[IndexedDocument]
    name: NotRequired[str]
    vector_backend: NotRequired[str | None]
    embedding_profile: NotRequired[str | None]
    dataset_key: NotRequired[str | None]


class StoredMessage(TypedDict):
    """Persisted conversation-message structure."""
    __pydantic_config__ = ConfigDict(extra="allow")

    role: Literal["user", "assistant"]
    content: str
    conversation_id: NotRequired[str | None]
    conversation_title: NotRequired[str]
    answer_kind: NotRequired[Literal["general", "document"]]
    sources: NotRequired[list[dict]]


MANIFEST_ADAPTER = TypeAdapter(SessionManifest)
HISTORY_ADAPTER = TypeAdapter(list[StoredMessage])


class KeyedLocks:
    """Independent locks keyed by session/resource identifier."""
    def __init__(self) -> None:
        """Initializes KeyedLocks and stores its dependencies, settings, and runtime state."""
        self._registry_lock = threading.Lock()
        self._locks = WeakValueDictionary()

    @contextmanager
    def hold(self, key: Hashable) -> Iterator[None]:
        """Returns a lock context for the selected key."""
        with self._registry_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.RLock()
        with lock:
            yield


class SessionStorage:
    """Session creation, access checks, manifests, histories, and safe file writes."""
    def __init__(self, root: Path):
        """Initializes SessionStorage and stores its dependencies, settings, and runtime state."""
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.index_locks = KeyedLocks()
        self.conversation_locks = KeyedLocks()
        self.general_chat_lock = threading.RLock()

    def general_history_path(self, owner: str) -> Path:
        """Returns the safe path to one owner's general chat history."""
        owner_key = sha256(owner.encode("utf-8")).hexdigest()
        return self.root.parent / "general_chat" / f"{owner_key}.json"

    def path(self, sid: str) -> Path:
        """Returns the storage directory for a session."""
        require_session_id(sid)
        return self.root / sid

    def create(self, owner: str, name: str = "My Knowledge Base") -> dict:
        """Creates an owned knowledge-base folder, manifest, and empty chat history."""
        name = name.strip()
        if not name or len(name) > 80:
            raise HTTPException(status_code=422, detail="Knowledge base name must be between 1 and 80 characters.")
        with self.lock:
            sid = uuid.uuid4().hex
            folder = self.path(sid)
            folder.mkdir(mode=0o700)
            manifest = SessionManifest(
                session_id=sid, owner=owner, created_at=utc_now(), documents=[], name=name,
            )
            self.save_manifest(manifest)
            self.write_json(folder / "history.json", [])
            return self.public_manifest(manifest)

    def owned(self, sid: str, owner: str) -> SessionManifest:
        """Loads a session manifest only when it belongs to the requesting owner."""
        manifest_path = self.path(sid) / "manifest.json"
        with self.lock:
            manifest = self.read_json(manifest_path, fallback={})
        if manifest.get("owner") != owner:
            raise HTTPException(status_code=404, detail="Session not found")
        return MANIFEST_ADAPTER.validate_python(manifest)

    def save_manifest(self, manifest: SessionManifest) -> None:
        """Writes the session manifest to its storage directory."""
        with self.lock:
            self.write_json(self.path(manifest["session_id"]) / "manifest.json", manifest)

    def list_owned(self, owner: str) -> list[dict]:
        """Returns public manifests for all sessions owned by the user."""
        manifests = []
        for folder in self.root.iterdir():
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                manifest = self.owned(folder.name, owner)
            except HTTPException as error:
                if error.status_code in (400, 404):
                    continue
                raise
            manifests.append(self.public_manifest(manifest))
        return sorted(manifests, key=lambda manifest: manifest["created_at"], reverse=True)

    def read_history(self, path: Path) -> list[StoredMessage]:
        """Loads and validates stored conversation messages."""
        return HISTORY_ADAPTER.validate_python(self.read_json(path))

    @staticmethod
    def public_manifest(manifest: SessionManifest) -> dict:
        """Returns the safe public fields from a session manifest."""
        return {
            "session_id": manifest["session_id"],
            "name": manifest.get("name", "My Knowledge Base"),
            "created_at": manifest["created_at"],
            "documents": manifest["documents"],
        }

    @staticmethod
    def read_json(path: Path, fallback=None):
        """Reads a JSON file and returns the fallback when the file is absent."""
        if not path.exists():
            return fallback if fallback is not None else []
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _tmp(path: Path) -> tuple[int, str]:
        """Creates a unique temporary path beside the target file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        return tempfile.mkstemp(prefix=".pending-", suffix=path.suffix, dir=str(path.parent))

    @classmethod
    @contextmanager
    def _atomic_file(cls, path: Path, mode: str, **options):
        """Writes a file through a temporary path and replaces the target atomically."""
        fd, tmp = cls._tmp(path)
        try:
            with os.fdopen(fd, mode, **options) as f:
                yield f
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @classmethod
    def write_json(cls, path: Path, obj) -> None:
        """Writes JSON safely using an atomic file replacement."""
        with cls._atomic_file(path, "w", encoding="utf-8") as file:
            json.dump(obj, file, ensure_ascii=False, indent=2)

    @classmethod
    def write_bytes(cls, path: Path, content: bytes) -> None:
        """Writes binary content safely using an atomic file replacement."""
        with cls._atomic_file(path, "wb") as file:
            file.write(content)


    def delete(self, sid: str, owner: str) -> None:
        """Deletes an owned session and its stored files."""
        import shutil
        with self.lock:
            self.owned(sid, owner)
            shutil.rmtree(self.path(sid))
