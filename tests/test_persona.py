"""Tests for engine/persona.py."""

from __future__ import annotations

import json

import pytest

from engine.persona import BehaviorExample, Persona


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def minimal_persona() -> Persona:
    return Persona(
        id="test-persona",
        name="測試角色",
        persona_type="individual",
        identity_prompt="你是一個測試角色，用於單元測試。",
        behavior_examples=[],
        constraints=[],
    )


@pytest.fixture
def full_persona() -> Persona:
    return Persona(
        id="full-persona",
        name="完整測試角色",
        persona_type="group",
        identity_prompt="你代表一個完整測試用的角色群體。",
        behavior_examples=[
            BehaviorExample(
                situation="面對挑戰",
                action="冷靜分析後採取行動",
                reasoning="理性決策優先",
            ),
            BehaviorExample(
                situation="遇到機會",
                action="積極把握",
                # no reasoning
            ),
        ],
        constraints=["必須保持理性", "不得做出破壞性決定"],
        metadata={"category": "test"},
        current_state={"mood": "neutral", "confidence": 0.8},
    )


# ------------------------------------------------------------------
# build_system_prompt tests
# ------------------------------------------------------------------

class TestBuildSystemPrompt:
    def test_contains_name(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert "完整測試角色" in prompt

    def test_contains_identity(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert full_persona.identity_prompt in prompt

    def test_contains_behavior_examples(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert "面對挑戰" in prompt
        assert "冷靜分析後採取行動" in prompt
        assert "理性決策優先" in prompt
        assert "遇到機會" in prompt
        assert "積極把握" in prompt

    def test_reasoning_only_when_present(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        # First example has reasoning -> should appear with 邏輯 label
        assert "邏輯：理性決策優先" in prompt

    def test_contains_constraints(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert "必須保持理性" in prompt
        assert "不得做出破壞性決定" in prompt
        # Constraints formatted as bullet list
        assert "- 必須保持理性" in prompt

    def test_contains_current_state(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert "當前狀態" in prompt
        assert "neutral" in prompt
        assert "0.8" in prompt

    def test_no_current_state_section_when_empty(self, minimal_persona: Persona):
        prompt = minimal_persona.build_system_prompt()
        assert "當前狀態" not in prompt

    def test_no_constraints_section_when_empty(self, minimal_persona: Persona):
        prompt = minimal_persona.build_system_prompt()
        assert "## 限制" not in prompt

    def test_no_behavior_section_when_empty(self, minimal_persona: Persona):
        prompt = minimal_persona.build_system_prompt()
        assert "行為準則" not in prompt

    def test_prompt_header(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert prompt.startswith("你是 完整測試角色。")

    def test_identity_section_header(self, full_persona: Persona):
        prompt = full_persona.build_system_prompt()
        assert "## 身份" in prompt


# ------------------------------------------------------------------
# update_state tests
# ------------------------------------------------------------------

class TestUpdateState:
    def test_adds_new_key(self, full_persona: Persona):
        full_persona.update_state({"stress_level": "high"})
        assert full_persona.current_state["stress_level"] == "high"

    def test_updates_existing_key(self, full_persona: Persona):
        full_persona.update_state({"mood": "excited"})
        assert full_persona.current_state["mood"] == "excited"

    def test_preserves_untouched_keys(self, full_persona: Persona):
        full_persona.update_state({"stress_level": "low"})
        assert full_persona.current_state["confidence"] == 0.8

    def test_merge_multiple_keys(self, minimal_persona: Persona):
        minimal_persona.update_state({"a": 1, "b": 2})
        assert minimal_persona.current_state == {"a": 1, "b": 2}

    def test_state_reflected_in_prompt(self, full_persona: Persona):
        full_persona.update_state({"new_key": "new_value"})
        prompt = full_persona.build_system_prompt()
        assert "new_value" in prompt


# ------------------------------------------------------------------
# Serialisation tests
# ------------------------------------------------------------------

class TestSerialization:
    def test_round_trip_json(self, full_persona: Persona):
        json_str = full_persona.model_dump_json()
        data = json.loads(json_str)
        restored = Persona.model_validate(data)
        assert restored.id == full_persona.id
        assert restored.name == full_persona.name
        assert len(restored.behavior_examples) == len(full_persona.behavior_examples)
        assert restored.constraints == full_persona.constraints
        assert restored.current_state == full_persona.current_state

    def test_optional_reasoning_none(self):
        example = BehaviorExample(situation="s", action="a")
        assert example.reasoning is None

    def test_metadata_defaults_to_empty_dict(self):
        p = Persona(
            id="x",
            name="X",
            persona_type="individual",
            identity_prompt="Test",
        )
        assert p.metadata == {}
        assert p.current_state == {}
        assert p.behavior_examples == []
        assert p.constraints == []
