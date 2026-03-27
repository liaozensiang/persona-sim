"""Moderator – controls turn order and termination logic."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from engine.scenario import Scenario
    from engine.session import TurnRecord
    from llm.vllm_client import VLLMClient


class Moderator:
    """Orchestrates the simulation: chooses speakers and decides termination."""

    def __init__(self, scenario: "Scenario", llm_client: Optional["VLLMClient"] = None) -> None:
        self.scenario = scenario
        self.llm = llm_client
        self._round_robin_idx: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next_speaker(self, history: list["TurnRecord"]) -> str:
        """Return the persona_id of the next speaker.

        Strategy selection is driven by ``scenario.rules.turn_order``.
        """
        # Skip event-only records (persona_id == "[EVENT]") when determining
        # real participant history.
        if self.scenario.rules.turn_order == "round_robin":
            return self._next_round_robin()
        elif self.scenario.rules.turn_order == "moderator_driven":
            return self._next_moderator_driven(history)
        else:
            # Fallback to round-robin for unknown strategies
            return self._next_round_robin()

    def should_terminate(self, history: list["TurnRecord"]) -> bool:
        """Return True when the simulation should stop."""
        real_turns = [t for t in history if t.persona_id != "[EVENT]"]
        if len(real_turns) >= self.scenario.rules.max_turns:
            return True
        return False

    def get_context_injection(self, turn: int) -> Optional[str]:
        """Return optional extra context to inject at *turn* (1-based).

        Currently a no-op placeholder; callers may override or extend this.
        """
        return None

    def get_instruction(self, next_persona_id: str, history: list["TurnRecord"]) -> str:
        """Return the instruction string addressed to the upcoming speaker."""
        # Retrieve persona name from scenario context if available (done at
        # call site where personas dict exists); here we use the ID as a
        # fallback label.
        real_turns = [t for t in history if t.persona_id != "[EVENT]"]
        turn_number = len(real_turns) + 1
        single_persona = len(self.scenario.personas) == 1

        # For single-persona scenarios, generate a fresh follow-up question each turn
        if single_persona and turn_number > 1 and self.llm is not None:
            last_response = real_turns[-1].content[:300]
            system_prompt = (
                "You are a journalist conducting an interview. "
                "Based on the interviewee's last answer, ask a sharp, specific follow-up question. "
                "Output only the question, nothing else."
            )
            user_msg = f"The interviewee just said:\n{last_response}\n\nYour follow-up question:"
            try:
                question = self.llm.complete(
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=0.9,
                    max_tokens=128,
                    enable_thinking=False,
                )
                return (
                    f"A reporter follows up: {question.strip()}\n"
                    f"請以 {next_persona_id} 的身份回應這個問題。"
                )
            except Exception:
                pass

        # Default: reference last speaker for multi-persona scenarios
        recent = real_turns[-3:]
        lines = [f"現在請 {next_persona_id} 發言。"]
        if recent and not single_persona:
            last = recent[-1]
            lines.append(f"上一位發言者（{last.role_label}）說：{last.content[:80]}…")
        lines.append("請針對當前情境給出你的立場和行動。")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _next_round_robin(self) -> str:
        personas = self.scenario.personas
        speaker = personas[self._round_robin_idx % len(personas)]
        self._round_robin_idx += 1
        return speaker

    def _next_moderator_driven(self, history: list["TurnRecord"]) -> str:
        """Use the LLM to choose the next speaker; fallback to round-robin."""
        if self.llm is None:
            return self._next_round_robin()

        history_summary = "\n".join(
            f"{t.role_label}: {t.content[:120]}" for t in history[-6:] if t.persona_id != "[EVENT]"
        )
        system_prompt = (
            "你是模擬主持人。根據以下對話歷史，從候選人中選出最適合下一個發言的角色。"
            "只輸出該角色的 ID，不要有其他文字。"
        )
        candidates_json = json.dumps(self.scenario.personas, ensure_ascii=False)
        user_message = (
            f"候選角色 ID 列表：{candidates_json}\n\n"
            f"最近對話：\n{history_summary}\n\n"
            "請輸出下一個發言者的 ID："
        )
        try:
            result = self.llm.complete(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                temperature=0.0,
                max_tokens=64,
                enable_thinking=False,
            )
            chosen = result.strip().strip('"').strip("'")
            if chosen in self.scenario.personas:
                return chosen
        except Exception:
            pass
        return self._next_round_robin()
