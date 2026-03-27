"""JSON file-backed CRUD store for Persona objects."""

from __future__ import annotations

import json
from pathlib import Path

from engine.persona import Persona


class PersonaStore:
    """Persist Persona objects as individual JSON files under *data_dir*."""

    def __init__(self, data_dir: str = "data/personas") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def save(self, persona: Persona) -> None:
        """Write *persona* to disk, overwriting any existing file."""
        path = self._path(persona.id)
        path.write_text(
            persona.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def get(self, persona_id: str) -> Persona:
        """Load and return the Persona with *persona_id*.

        Raises FileNotFoundError when not found.
        """
        path = self._path(persona_id)
        if not path.exists():
            raise FileNotFoundError(f"Persona '{persona_id}' not found.")
        data = json.loads(path.read_text(encoding="utf-8"))
        return Persona.model_validate(data)

    def list_all(self) -> list[Persona]:
        """Return all stored personas sorted by ID."""
        personas: list[Persona] = []
        for p in sorted(self.data_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                personas.append(Persona.model_validate(data))
            except Exception:
                # Skip corrupt files
                continue
        return personas

    def delete(self, persona_id: str) -> bool:
        """Delete the persona file.  Returns True if deleted, False if not found."""
        path = self._path(persona_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def exists(self, persona_id: str) -> bool:
        """Return True when a file for *persona_id* exists on disk."""
        return self._path(persona_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _path(self, persona_id: str) -> Path:
        # Sanitise the ID to prevent path traversal
        safe_id = persona_id.replace("/", "_").replace("\\", "_")
        return self.data_dir / f"{safe_id}.json"
