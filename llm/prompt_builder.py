"""Prompt construction utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.session import TurnRecord


class PromptBuilder:
    """Static helpers for assembling LLM prompts."""

    @staticmethod
    def build_user_message(
        world_context: str,
        trigger_event: str,
        history: list["TurnRecord"],
        persona_name: str,
        moderator_instruction: str = "",
        recent_turns: int = 10,
    ) -> str:
        """Build the user-role message passed to a persona on its turn.

        Format:
          [當前情境背景]
          {world_context}

          [觸發事件]
          {trigger_event}

          [最近對話記錄]
          {role_label}: {content}
          ...

          [主持人提示]
          {moderator_instruction}   (omitted when empty)

          請以 {persona_name} 的身份回應。
        """
        parts: list[str] = []

        parts.append("[當前情境背景]")
        parts.append(world_context)
        parts.append("")

        parts.append("[觸發事件]")
        parts.append(trigger_event)
        parts.append("")

        # Recent conversation history (trimmed to *recent_turns*)
        recent = history[-recent_turns:] if history else []
        if recent:
            parts.append("[最近對話記錄]")
            for turn in recent:
                parts.append(f"{turn.role_label}: {turn.content}")
            parts.append("")

        if moderator_instruction:
            parts.append("[主持人提示]")
            parts.append(moderator_instruction)
            parts.append("")

        parts.append(f"請以 {persona_name} 的身份回應。")

        return "\n".join(parts)

    @staticmethod
    def build_analysis_prompt(history: list["TurnRecord"], analysis_type: str) -> str:
        """Build an analysis prompt for a given *analysis_type*.

        Supported types:
          - "summary"    – overall narrative summary
          - "decisions"  – key decisions per persona
          - "stance"     – stance tracking (generic, not persona-specific)
        """
        transcript = "\n".join(
            f"[輪次 {t.turn_id}] {t.role_label}: {t.content}"
            for t in history
        )

        if analysis_type == "summary":
            return (
                f"請根據以下模擬對話記錄，撰寫一份簡明的中文摘要，"
                f"說明各方立場、主要爭議點和最終走向。\n\n"
                f"對話記錄：\n{transcript}\n\n摘要："
            )

        elif analysis_type == "decisions":
            return (
                f"請從以下模擬對話記錄中，提取每個角色所做的關鍵決策。"
                f"以 JSON 陣列格式輸出，每個元素包含 persona_id、role_label、decision、turn_id 欄位。"
                f"只輸出 JSON。\n\n對話記錄：\n{transcript}\n\n決策列表："
            )

        elif analysis_type == "stance":
            return (
                f"請分析以下模擬對話中各角色的立場演變。"
                f"以 JSON 物件格式輸出，key 為角色標籤，value 為立場演變描述陣列。"
                f"只輸出 JSON。\n\n對話記錄：\n{transcript}\n\n立場分析："
            )

        else:
            # Generic fallback
            return (
                f"請對以下模擬對話記錄進行 {analysis_type} 分析。\n\n"
                f"對話記錄：\n{transcript}\n\n分析："
            )
