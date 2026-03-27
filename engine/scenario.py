"""Scenario data model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScenarioRules(BaseModel):
    """Rules controlling simulation behaviour."""

    max_turns: int = 20
    turn_order: str = "round_robin"  # "round_robin" | "moderator_driven"
    allow_event_injection: bool = True


class Scenario(BaseModel):
    """A complete simulation scenario definition."""

    id: str
    title: str
    world_context: str
    trigger_event: str
    personas: list[str]  # ordered list of persona IDs
    rules: ScenarioRules = Field(default_factory=ScenarioRules)
