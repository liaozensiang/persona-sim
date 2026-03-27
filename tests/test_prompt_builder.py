"""Tests for llm/prompt_builder.py."""

from __future__ import annotations

import pytest

from engine.session import TurnRecord
from llm.prompt_builder import PromptBuilder


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_turn(turn_id: int, persona_id: str, role_label: str, content: str) -> TurnRecord:
    return TurnRecord(
        turn_id=turn_id,
        persona_id=persona_id,
        role_label=role_label,
        content=content,
        timestamp=1_700_000_000.0 + turn_id,
    )


def _make_history(n: int) -> list[TurnRecord]:
    roles = ["角色甲", "角色乙"]
    ids = ["persona-a", "persona-b"]
    return [
        _make_turn(i + 1, ids[i % 2], roles[i % 2], f"第{i + 1}輪發言內容")
        for i in range(n)
    ]


# ------------------------------------------------------------------
# build_user_message tests
# ------------------------------------------------------------------

class TestBuildUserMessage:
    def test_contains_world_context(self):
        msg = PromptBuilder.build_user_message(
            world_context="這是世界背景",
            trigger_event="觸發事件",
            history=[],
            persona_name="測試角色",
        )
        assert "這是世界背景" in msg

    def test_contains_trigger_event(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="重要觸發事件",
            history=[],
            persona_name="測試角色",
        )
        assert "重要觸發事件" in msg

    def test_contains_persona_name(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=[],
            persona_name="特定角色名稱",
        )
        assert "特定角色名稱" in msg

    def test_empty_history_no_history_section(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=[],
            persona_name="角色",
        )
        assert "最近對話記錄" not in msg

    def test_history_included_when_present(self):
        history = _make_history(3)
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=history,
            persona_name="角色",
        )
        assert "最近對話記錄" in msg
        assert "第1輪發言內容" in msg

    def test_history_content_in_message(self):
        history = [_make_turn(1, "pid", "角色標籤", "重要發言內容")]
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=history,
            persona_name="角色",
        )
        assert "重要發言內容" in msg
        assert "角色標籤" in msg

    def test_moderator_instruction_included(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=[],
            persona_name="角色",
            moderator_instruction="請針對以下議題回應",
        )
        assert "主持人提示" in msg
        assert "請針對以下議題回應" in msg

    def test_moderator_instruction_omitted_when_empty(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=[],
            persona_name="角色",
            moderator_instruction="",
        )
        assert "主持人提示" not in msg

    def test_recent_turns_limiting(self):
        """Only the last N turns should appear in the message."""
        history = _make_history(15)  # 15 turns
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=history,
            persona_name="角色",
            recent_turns=5,
        )
        # Turn 1-10 should not appear; turns 11-15 should appear
        assert "第15輪發言內容" in msg
        assert "第11輪發言內容" in msg
        assert "第1輪發言內容" not in msg
        assert "第5輪發言內容" not in msg

    def test_recent_turns_default_is_10(self):
        history = _make_history(15)
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=history,
            persona_name="角色",
        )
        # Default recent_turns=10: turns 6-15 included, 1-5 excluded
        assert "第15輪發言內容" in msg
        assert "第6輪發言內容" in msg
        assert "第1輪發言內容" not in msg

    def test_event_turns_included_in_history(self):
        history = [
            _make_turn(1, "[EVENT]", "[事件]", "突發事件發生"),
            _make_turn(2, "persona-a", "角色甲", "對事件的回應"),
        ]
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=history,
            persona_name="角色甲",
        )
        assert "突發事件發生" in msg

    def test_section_headers_present(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=_make_history(2),
            persona_name="角色",
            moderator_instruction="指令",
        )
        assert "[當前情境背景]" in msg
        assert "[觸發事件]" in msg
        assert "[最近對話記錄]" in msg
        assert "[主持人提示]" in msg

    def test_response_instruction_at_end(self):
        msg = PromptBuilder.build_user_message(
            world_context="背景",
            trigger_event="事件",
            history=[],
            persona_name="某角色",
        )
        assert msg.endswith("請以 某角色 的身份回應。")


# ------------------------------------------------------------------
# build_analysis_prompt tests
# ------------------------------------------------------------------

class TestBuildAnalysisPrompt:
    def test_summary_prompt(self):
        history = _make_history(3)
        prompt = PromptBuilder.build_analysis_prompt(history, "summary")
        assert "摘要" in prompt
        assert "第1輪" in prompt or "輪次" in prompt

    def test_decisions_prompt(self):
        history = _make_history(2)
        prompt = PromptBuilder.build_analysis_prompt(history, "decisions")
        assert "JSON" in prompt
        assert "決策" in prompt

    def test_stance_prompt(self):
        history = _make_history(2)
        prompt = PromptBuilder.build_analysis_prompt(history, "stance")
        assert "立場" in prompt
        assert "JSON" in prompt

    def test_generic_analysis_type(self):
        history = _make_history(1)
        prompt = PromptBuilder.build_analysis_prompt(history, "custom_analysis")
        assert "custom_analysis" in prompt

    def test_history_transcript_included(self):
        history = [_make_turn(1, "pid", "角色", "獨特發言內容XYZ")]
        prompt = PromptBuilder.build_analysis_prompt(history, "summary")
        assert "獨特發言內容XYZ" in prompt

    def test_empty_history(self):
        # Should not raise
        prompt = PromptBuilder.build_analysis_prompt([], "summary")
        assert isinstance(prompt, str)
        assert len(prompt) > 0
