"""Persona data model with prompt assembly."""

from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field


class BehaviorExample(BaseModel):
    """A single behavioural example used for few-shot prompting."""

    situation: str
    action: str
    reasoning: Optional[str] = None


class Persona(BaseModel):
    """Full persona definition including identity, examples, and constraints."""

    id: str
    name: str
    persona_type: str  # "individual" | "group"
    identity_prompt: str
    behavior_examples: list[BehaviorExample] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    current_state: dict = Field(default_factory=dict)

    def build_system_prompt(self) -> str:
        """Assemble the full system prompt for this persona.

        Format:
          1. identity_prompt as role setting
          2. behavior_examples as few-shot examples
          3. constraints as boundary conditions
          4. current_state as JSON (omitted when empty)
        """
        parts: list[str] = []

        # Role header
        parts.append(f"你是 {self.name}。\n")

        # Identity section
        parts.append("## 身份")
        parts.append(self.identity_prompt)
        parts.append("")

        # Behaviour examples section
        if self.behavior_examples:
            parts.append("## 行為準則（從以下歷史行為中學習）")
            for example in self.behavior_examples:
                parts.append(f"情境：{example.situation}")
                parts.append(f"你的回應：{example.action}")
                if example.reasoning:
                    parts.append(f"邏輯：{example.reasoning}")
                parts.append("")

        # Constraints section
        if self.constraints:
            parts.append("## 限制")
            for constraint in self.constraints:
                parts.append(f"- {constraint}")
            parts.append("")

        # Current state section (only when non-empty)
        if self.current_state:
            parts.append("## 當前狀態")
            parts.append(json.dumps(self.current_state, ensure_ascii=False, indent=2))
            parts.append("")

        return "\n".join(parts).rstrip()

    def update_state(self, state_update: dict) -> None:
        """Merge *state_update* into the persona's current_state."""
        self.current_state.update(state_update)
