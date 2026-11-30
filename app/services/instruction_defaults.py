"""Per-user defaults for Analysis and Compare instructions."""

from hashlib import sha256
from pathlib import Path
from threading import Lock

from app.ai_module.schemas import DocumentWorkflow, InstructionDefaults
from app.services.session_storage import SessionStorage


class InstructionDefaultsStore:
    """Per-owner custom-instruction persistence."""
    def __init__(self, root: Path):
        """Initializes InstructionDefaultsStore and stores its dependencies, settings, and runtime state."""
        self.root = root.resolve()
        self._lock = Lock()

    def _path(self, owner: str) -> Path:
        """Returns the safe storage path for one owner's instruction defaults."""
        owner_key = sha256(owner.encode("utf-8")).hexdigest()
        return self.root / f"{owner_key}.json"

    def get(self, owner: str) -> InstructionDefaults:
        """Loads and validates the owner's saved workflow instructions."""
        with self._lock:
            values = SessionStorage.read_json(self._path(owner), fallback={})
        return InstructionDefaults.model_validate(values)

    def save(self, owner: str, workflow: DocumentWorkflow, instructions: str) -> None:
        """Saves or clears the owner's default instructions for one workflow."""
        path = self._path(owner)
        with self._lock:
            values = SessionStorage.read_json(path, fallback={})
            values[workflow] = instructions
            SessionStorage.write_json(path, values)
