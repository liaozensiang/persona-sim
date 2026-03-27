"""JSON file-backed CRUD store for Scenario objects."""

from __future__ import annotations

import json
from pathlib import Path

from engine.scenario import Scenario


class ScenarioStore:
    """Persist Scenario objects as individual JSON files under *data_dir*."""

    def __init__(self, data_dir: str = "data/scenarios") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def save(self, scenario: Scenario) -> None:
        """Write *scenario* to disk, overwriting any existing file."""
        path = self._path(scenario.id)
        path.write_text(
            scenario.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def get(self, scenario_id: str) -> Scenario:
        """Load and return the Scenario with *scenario_id*.

        Raises FileNotFoundError when not found.
        """
        path = self._path(scenario_id)
        if not path.exists():
            raise FileNotFoundError(f"Scenario '{scenario_id}' not found.")
        data = json.loads(path.read_text(encoding="utf-8"))
        return Scenario.model_validate(data)

    def list_all(self) -> list[Scenario]:
        """Return all stored scenarios sorted by ID."""
        scenarios: list[Scenario] = []
        for p in sorted(self.data_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                scenarios.append(Scenario.model_validate(data))
            except Exception:
                continue
        return scenarios

    def delete(self, scenario_id: str) -> bool:
        """Delete the scenario file.  Returns True if deleted, False if not found."""
        path = self._path(scenario_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def exists(self, scenario_id: str) -> bool:
        """Return True when a file for *scenario_id* exists on disk."""
        return self._path(scenario_id).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _path(self, scenario_id: str) -> Path:
        safe_id = scenario_id.replace("/", "_").replace("\\", "_")
        return self.data_dir / f"{safe_id}.json"
