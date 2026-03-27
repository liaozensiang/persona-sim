"""Post-simulation analysis utilities."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from engine.session import TurnRecord
    from llm.vllm_client import VLLMClient


class SessionAnalyzer:
    """Analyses completed simulation history."""

    def __init__(self, llm_client: Optional["VLLMClient"] = None) -> None:
        self.llm = llm_client

    # ------------------------------------------------------------------
    # Public analysis methods
    # ------------------------------------------------------------------

    def summarize(self, history: list["TurnRecord"]) -> str:
        """Generate a narrative summary of the simulation via the LLM.

        Falls back to a simple text summary when no LLM is configured.
        """
        if not self.llm:
            return self._simple_summary(history)

        transcript = self._format_transcript(history)
        system_prompt = (
            "你是一位模擬分析師。請根據以下角色扮演對話記錄，"
            "撰寫一份精簡的中文摘要，說明各方立場、主要爭議點和最終走向。"
        )
        user_message = f"以下是模擬對話記錄：\n\n{transcript}\n\n請提供摘要："
        return self.llm.complete(
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_message}],
            temperature=0.3,
            max_tokens=1024,
        )

    def extract_decisions(self, history: list["TurnRecord"]) -> list[dict]:
        """Extract key decisions made by each persona during the simulation."""
        if not self.llm:
            return self._simple_decisions(history)

        transcript = self._format_transcript(history)
        system_prompt = (
            "你是一位模擬分析師。請從對話記錄中提取每個角色所做的關鍵決策。"
            "以 JSON 陣列格式輸出，每個元素包含 persona_id、role_label、decision、turn_id 欄位。"
            "只輸出 JSON，不要其他文字。"
        )
        user_message = f"對話記錄：\n\n{transcript}\n\n請提取關鍵決策（JSON 格式）："
        try:
            raw = self.llm.complete(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                temperature=0.1,
                max_tokens=1024,
            )
            # Strip markdown code fences if present
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(cleaned)
        except Exception:
            return self._simple_decisions(history)

    def stance_timeline(self, persona_id: str, history: list["TurnRecord"]) -> list[dict]:
        """Track stance changes for a specific persona across all their turns."""
        persona_turns = [t for t in history if t.persona_id == persona_id]
        if not persona_turns:
            return []

        if not self.llm:
            return [
                {
                    "turn_id": t.turn_id,
                    "content_snippet": t.content[:200],
                    "stance": "unknown",
                }
                for t in persona_turns
            ]

        transcript = "\n".join(
            f"第{t.turn_id}輪：{t.content}" for t in persona_turns
        )
        system_prompt = (
            "你是一位模擬分析師。請分析特定角色在模擬中的立場演變。"
            "以 JSON 陣列格式輸出，每個元素包含 turn_id（整數）、stance（簡短描述立場）、"
            "content_snippet（該輪內容摘要，最多80字）欄位。只輸出 JSON。"
        )
        user_message = f"角色 {persona_id} 的發言記錄：\n\n{transcript}\n\n請分析立場演變："
        try:
            raw = self.llm.complete(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                temperature=0.1,
                max_tokens=1024,
            )
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(cleaned)
        except Exception:
            return [
                {
                    "turn_id": t.turn_id,
                    "content_snippet": t.content[:200],
                    "stance": "unknown",
                }
                for t in persona_turns
            ]

    def full_analysis(self, history: list["TurnRecord"], personas: dict) -> dict:
        """Combine all analysis types into a single report dict."""
        summary = self.summarize(history)
        decisions = self.extract_decisions(history)

        stances: dict[str, list[dict]] = {}
        for pid in personas:
            stances[pid] = self.stance_timeline(pid, history)

        turn_count = len([t for t in history if t.persona_id != "[EVENT]"])
        event_count = len([t for t in history if t.persona_id == "[EVENT]"])

        return {
            "summary": summary,
            "decisions": decisions,
            "stance_timelines": stances,
            "statistics": {
                "total_turns": turn_count,
                "event_injections": event_count,
                "participants": list(personas.keys()),
            },
        }

    # ------------------------------------------------------------------
    # Private helpers (no-LLM fallbacks)
    # ------------------------------------------------------------------

    def _format_transcript(self, history: list["TurnRecord"]) -> str:
        lines = []
        for t in history:
            lines.append(f"[輪次 {t.turn_id}] {t.role_label}: {t.content}")
        return "\n".join(lines)

    def _simple_summary(self, history: list["TurnRecord"]) -> str:
        real = [t for t in history if t.persona_id != "[EVENT]"]
        if not real:
            return "模擬尚未產生任何對話。"
        participants = list({t.role_label for t in real})
        return (
            f"模擬共進行 {len(real)} 輪對話，"
            f"參與者：{', '.join(participants)}。"
            f"（無 LLM 連線，無法生成詳細摘要。）"
        )

    def _simple_decisions(self, history: list["TurnRecord"]) -> list[dict]:
        return [
            {
                "persona_id": t.persona_id,
                "role_label": t.role_label,
                "decision": t.content[:120],
                "turn_id": t.turn_id,
            }
            for t in history
            if t.persona_id != "[EVENT]"
        ]
