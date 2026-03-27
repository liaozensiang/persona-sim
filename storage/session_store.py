"""JSON file-backed store for simulation session records."""

from __future__ import annotations

import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from engine.session import TurnRecord


class SessionRecord(BaseModel):
    """Persisted representation of a simulation session."""

    id: str
    scenario_id: str
    turn_history: list[TurnRecord] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    completed: bool = False
    metadata: dict = Field(default_factory=dict)


class SessionStore:
    """Persist SessionRecord objects as individual JSON files."""

    def __init__(self, data_dir: str = "data/sessions") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def save(self, record: SessionRecord) -> None:
        """Write *record* to disk, overwriting any existing file."""
        path = self._path(record.id)
        path.write_text(
            record.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def get(self, session_id: str) -> SessionRecord:
        """Load and return the SessionRecord with *session_id*.

        Raises FileNotFoundError when not found.
        """
        path = self._path(session_id)
        if not path.exists():
            raise FileNotFoundError(f"Session '{session_id}' not found.")
        data = json.loads(path.read_text(encoding="utf-8"))
        return SessionRecord.model_validate(data)

    def list_all(self) -> list[SessionRecord]:
        """Return all stored session records sorted by creation time (newest first)."""
        records: list[SessionRecord] = []
        for p in self.data_dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                records.append(SessionRecord.model_validate(data))
            except Exception:
                continue
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def update_history(self, session_id: str, history: list[TurnRecord]) -> None:
        """Overwrite the turn_history field for an existing session."""
        record = self.get(session_id)
        record.turn_history = history
        self.save(record)

    def mark_completed(self, session_id: str) -> None:
        """Mark a session as completed."""
        record = self.get(session_id)
        record.completed = True
        self.save(record)

    def exists(self, session_id: str) -> bool:
        return self._path(session_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _path(self, session_id: str) -> Path:
        safe_id = session_id.replace("/", "_").replace("\\", "_")
        return self.data_dir / f"{safe_id}.json"
