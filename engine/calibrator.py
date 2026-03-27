"""Persona auto-calibration via LLM-driven iterative prompt refinement."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.persona import Persona
    from llm.vllm_client import VLLMClient


class PersonaCalibrator:
    """Iteratively refine a persona's identity_prompt to match example behaviors.

    Algorithm per iteration:
      1. Batch-generate responses for all examples in parallel (thinking ON).
      2. Batch-judge all responses in parallel (thinking OFF — just JSON scoring).
      3. If avg score >= CONVERGENCE_THRESHOLD, stop.
      4. Revise identity_prompt based on gaps (thinking OFF — structured rewrite).

    This cuts per-iteration wall time from 2N+1 sequential LLM calls down to
    3 batched waits, and eliminates <think> overhead for the scoring/rewrite steps.
    """

    CONVERGENCE_THRESHOLD = 7.5

    def __init__(self, llm_client: "VLLMClient") -> None:
        self.llm = llm_client

    def calibrate(
        self,
        persona: "Persona",
        examples: list[dict],
        max_iterations: int = 5,
    ) -> tuple["Persona", list[dict], bool]:
        """Return (calibrated_persona, iteration_log, converged).

        *examples* is a list of dicts with keys:
          - situation (str, required)
          - expected_action (str, required)
          - reasoning (str, optional)
        """
        import copy
        persona = copy.deepcopy(persona)
        log: list[dict] = []

        for i in range(max_iterations):
            system_prompt = persona.build_system_prompt()

            # ----------------------------------------------------------
            # Step 1: batch-generate responses (parallel, thinking ON)
            # ----------------------------------------------------------
            gen_requests = [
                {
                    "system_prompt": system_prompt,
                    "messages": [{"role": "user", "content": ex["situation"]}],
                    "temperature": 0.7,
                    "max_tokens": 200,
                    "enable_thinking": True,
                }
                for ex in examples
            ]
            responses = self.llm.complete_batch(gen_requests)

            # ----------------------------------------------------------
            # Step 2: batch-judge responses (parallel, thinking OFF)
            # ----------------------------------------------------------
            judge_requests = [
                {
                    "system_prompt": "You are a precise behavioral evaluator. Output only valid JSON.",
                    "messages": [{"role": "user", "content": self._judge_prompt(
                        ex["situation"], ex["expected_action"], resp
                    )}],
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                }
                for ex, resp in zip(examples, responses)
            ]
            judge_raws = self.llm.complete_batch(judge_requests)

            # Parse scores
            scores: list[float] = []
            feedbacks: list[dict] = []
            for ex, resp, raw in zip(examples, responses, judge_raws):
                score, feedback = self._parse_judge(raw)
                scores.append(score)
                feedbacks.append({
                    "situation": ex["situation"],
                    "expected": ex["expected_action"],
                    "actual": resp,
                    "score": score,
                    "feedback": feedback,
                })

            avg_score = sum(scores) / len(scores) if scores else 0.0
            log.append({
                "iteration": i + 1,
                "avg_score": round(avg_score, 2),
                "details": feedbacks,
            })

            if avg_score >= self.CONVERGENCE_THRESHOLD:
                return persona, log, True

            # ----------------------------------------------------------
            # Step 3: revise identity_prompt (single call, thinking OFF)
            # ----------------------------------------------------------
            persona.identity_prompt = self._revise_prompt(
                identity_prompt=persona.identity_prompt,
                persona_name=persona.name,
                feedbacks=feedbacks,
            )

        return persona, log, False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _judge_prompt(self, situation: str, expected: str, actual: str) -> str:
        return (
            "You are a behavioral similarity judge. "
            "Score how well the ACTUAL response matches the EXPECTED behavior in terms of "
            "tone, intent, style, and content. "
            "Output a JSON object with two keys: "
            '"score" (integer 1-10, where 10 is perfect match) and '
            '"feedback" (one sentence explaining the gap).\n\n'
            f"SITUATION: {situation}\n\n"
            f"EXPECTED BEHAVIOR: {expected}\n\n"
            f"ACTUAL RESPONSE: {actual}\n\n"
            "Output only valid JSON:"
        )

    def _parse_judge(self, raw: str) -> tuple[float, str]:
        """Parse a judge LLM response into (score, feedback)."""
        try:
            cleaned = re.sub(r"```[a-z]*\n?", "", raw).strip().rstrip("`").strip()
            data = json.loads(cleaned)
            score = float(data.get("score", 5))
            feedback = str(data.get("feedback", ""))
            return min(max(score, 1.0), 10.0), feedback
        except Exception:
            return 5.0, raw.strip()[:200]

    def _revise_prompt(
        self,
        identity_prompt: str,
        persona_name: str,
        feedbacks: list[dict],
    ) -> str:
        """Ask LLM to rewrite the identity_prompt to reduce the observed gaps."""
        gap_lines = "\n".join(
            f"- Situation: {f['situation']}\n"
            f"  Expected: {f['expected']}\n"
            f"  Got (score {f['score']}/10): {f['actual'][:120]}...\n"
            f"  Gap: {f['feedback']}"
            for f in feedbacks
            if f["score"] < self.CONVERGENCE_THRESHOLD
        )
        prompt = (
            f"You are refining the identity prompt for a persona named '{persona_name}'.\n\n"
            f"CURRENT IDENTITY PROMPT:\n{identity_prompt}\n\n"
            f"BEHAVIORAL GAPS OBSERVED:\n{gap_lines}\n\n"
            "Rewrite the identity prompt so the persona will produce responses "
            "closer to the expected behaviors. Keep it concise (under 200 words). "
            "Output only the new identity prompt text, nothing else:"
        )
        revised = self.llm.complete(
            system_prompt="You are a prompt engineer. Output only the revised identity prompt.",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=400,
            enable_thinking=False,
        )
        return revised.strip()
