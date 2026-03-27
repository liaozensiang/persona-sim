"""Main simulation loop."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from engine.moderator import Moderator
from engine.persona import Persona
from engine.scenario import Scenario

if TYPE_CHECKING:
    from llm.vllm_client import VLLMClient


class TurnRecord(BaseModel):
    """A single turn in the simulation."""

    turn_id: int
    persona_id: str
    role_label: str
    content: str
    timestamp: float = Field(default_factory=time.time)


class Session:
    """Orchestrates a full multi-persona simulation run."""

    def __init__(
        self,
        scenario: Scenario,
        llm_client: "VLLMClient",
        personas: dict[str, Persona],
    ) -> None:
        self.id: str = str(uuid4())
        self.scenario = scenario
        self.llm = llm_client
        self.personas = personas  # persona_id -> Persona
        self.history: list[TurnRecord] = []
        self.moderator = Moderator(scenario, llm_client)

    # ------------------------------------------------------------------
    # Core simulation methods
    # ------------------------------------------------------------------

    def run_turn(self) -> TurnRecord:
        """Execute a single turn and return the resulting TurnRecord.

        Steps:
          1. Moderator decides next speaker.
          2. Build the user message for that persona.
          3. Call LLM with persona's system prompt.
          4. Append TurnRecord to history and return it.
        """
        from llm.prompt_builder import PromptBuilder

        next_persona_id = self.moderator.next_speaker(self.history)
        persona = self.personas[next_persona_id]

        # Moderator instruction for this turn
        instruction = self.moderator.get_instruction(next_persona_id, self.history)
        # Optionally update instruction with real persona name
        instruction = instruction.replace(next_persona_id, persona.name)

        # Optional context injection
        turn_number = len([t for t in self.history if t.persona_id != "[EVENT]"]) + 1
        extra_context = self.moderator.get_context_injection(turn_number)
        if extra_context:
            self._append_event(extra_context)

        user_message = PromptBuilder.build_user_message(
            world_context=self.scenario.world_context,
            trigger_event=self.scenario.trigger_event,
            history=self.history,
            persona_name=persona.name,
            moderator_instruction=instruction,
        )

        system_prompt = persona.build_system_prompt()

        content = self.llm.complete(
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_message}],
            max_tokens=1024,
        )

        turn_id = len(self.history) + 1
        record = TurnRecord(
            turn_id=turn_id,
            persona_id=next_persona_id,
            role_label=persona.name,
            content=content,
            timestamp=time.time(),
        )
        self.history.append(record)
        return record

    def run(self, max_turns: Optional[int] = None) -> list[TurnRecord]:
        """Run the full simulation and return all TurnRecords.

        Stops when the moderator signals termination or *max_turns* is reached.
        *max_turns* overrides ``scenario.rules.max_turns`` when provided.
        """
        effective_max = max_turns if max_turns is not None else self.scenario.rules.max_turns

        while True:
            real_turns = [t for t in self.history if t.persona_id != "[EVENT]"]
            if len(real_turns) >= effective_max:
                break
            if self.moderator.should_terminate(self.history):
                break
            self.run_turn()

        return self.history

    def run_turn_stream(self):
        """Like run_turn() but yields SSE-style events for streaming.

        Yields:
          ('turn_start', {'persona_id': ..., 'role_label': ...})
          ('think',  think_text)       — full <think> content, collapsed in UI
          ('chunk',  content_chunk)    — streamed response text
          ('event',  description)      — if a context event is injected
          ('done',   TurnRecord)       — final record (also appended to history)
        """
        from llm.prompt_builder import PromptBuilder

        next_persona_id = self.moderator.next_speaker(self.history)
        persona = self.personas[next_persona_id]

        yield ("turn_start", {"persona_id": next_persona_id, "role_label": persona.name})

        instruction = self.moderator.get_instruction(next_persona_id, self.history)
        instruction = instruction.replace(next_persona_id, persona.name)

        turn_number = len([t for t in self.history if t.persona_id != "[EVENT]"]) + 1
        extra_context = self.moderator.get_context_injection(turn_number)
        if extra_context:
            self._append_event(extra_context)
            yield ("event", extra_context)

        user_message = PromptBuilder.build_user_message(
            world_context=self.scenario.world_context,
            trigger_event=self.scenario.trigger_event,
            history=self.history,
            persona_name=persona.name,
            moderator_instruction=instruction,
        )

        full_content = ""
        for event_type, text in self.llm.stream_with_think(
            system_prompt=persona.build_system_prompt(),
            messages=[{"role": "user", "content": user_message}],
            max_tokens=1024,
        ):
            if event_type == "chunk":
                full_content += text
            yield (event_type, text)

        record = TurnRecord(
            turn_id=len(self.history) + 1,
            persona_id=next_persona_id,
            role_label=persona.name,
            content=full_content,
            timestamp=time.time(),
        )
        self.history.append(record)
        yield ("done", record)

    def inject_event(self, event_description: str) -> TurnRecord:
        """Inject an out-of-band event into the simulation history."""
        return self._append_event(event_description)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _append_event(self, description: str) -> TurnRecord:
        record = TurnRecord(
            turn_id=len(self.history) + 1,
            persona_id="[EVENT]",
            role_label="[事件]",
            content=description,
            timestamp=time.time(),
        )
        self.history.append(record)
        return record
