"""Tests for engine/session.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from engine.persona import BehaviorExample, Persona
from engine.scenario import Scenario, ScenarioRules
from engine.session import Session, TurnRecord


# ------------------------------------------------------------------
# Helpers / fixtures
# ------------------------------------------------------------------

def _make_persona(pid: str, name: str) -> Persona:
    return Persona(
        id=pid,
        name=name,
        persona_type="individual",
        identity_prompt=f"你是{name}。",
        behavior_examples=[],
        constraints=[],
    )


def _make_scenario(max_turns: int = 4, personas: list[str] | None = None) -> Scenario:
    return Scenario(
        id="test-scenario",
        title="測試場景",
        world_context="這是一個測試用的世界情境。",
        trigger_event="測試觸發事件發生了。",
        personas=personas or ["persona-a", "persona-b"],
        rules=ScenarioRules(max_turns=max_turns, turn_order="round_robin"),
    )


def _make_mock_llm(response: str = "模擬回應內容") -> MagicMock:
    mock = MagicMock()
    mock.complete.return_value = response
    return mock


@pytest.fixture
def session_2p() -> Session:
    """Session with two personas and a mock LLM."""
    scenario = _make_scenario(max_turns=4)
    personas = {
        "persona-a": _make_persona("persona-a", "角色甲"),
        "persona-b": _make_persona("persona-b", "角色乙"),
    }
    llm = _make_mock_llm()
    return Session(scenario=scenario, llm_client=llm, personas=personas)


# ------------------------------------------------------------------
# Initialisation tests
# ------------------------------------------------------------------

class TestSessionInit:
    def test_session_has_unique_id(self):
        s1 = Session(
            scenario=_make_scenario(),
            llm_client=_make_mock_llm(),
            personas={
                "persona-a": _make_persona("persona-a", "甲"),
                "persona-b": _make_persona("persona-b", "乙"),
            },
        )
        s2 = Session(
            scenario=_make_scenario(),
            llm_client=_make_mock_llm(),
            personas={
                "persona-a": _make_persona("persona-a", "甲"),
                "persona-b": _make_persona("persona-b", "乙"),
            },
        )
        assert s1.id != s2.id

    def test_history_starts_empty(self, session_2p: Session):
        assert session_2p.history == []

    def test_personas_stored(self, session_2p: Session):
        assert "persona-a" in session_2p.personas
        assert "persona-b" in session_2p.personas


# ------------------------------------------------------------------
# run_turn tests
# ------------------------------------------------------------------

class TestRunTurn:
    def test_returns_turn_record(self, session_2p: Session):
        record = session_2p.run_turn()
        assert isinstance(record, TurnRecord)

    def test_turn_appended_to_history(self, session_2p: Session):
        session_2p.run_turn()
        assert len(session_2p.history) == 1

    def test_turn_id_increments(self, session_2p: Session):
        t1 = session_2p.run_turn()
        t2 = session_2p.run_turn()
        assert t1.turn_id == 1
        assert t2.turn_id == 2

    def test_turn_content_from_llm(self, session_2p: Session):
        record = session_2p.run_turn()
        assert record.content == "模擬回應內容"

    def test_persona_id_set_correctly(self, session_2p: Session):
        t1 = session_2p.run_turn()
        assert t1.persona_id == "persona-a"  # round-robin starts with first

    def test_role_label_is_persona_name(self, session_2p: Session):
        t1 = session_2p.run_turn()
        assert t1.role_label == "角色甲"

    def test_round_robin_alternates(self, session_2p: Session):
        t1 = session_2p.run_turn()
        t2 = session_2p.run_turn()
        assert t1.persona_id != t2.persona_id

    def test_llm_called_with_system_prompt(self, session_2p: Session):
        session_2p.run_turn()
        call_kwargs = session_2p.llm.complete.call_args
        # system_prompt is first positional arg or keyword
        system_prompt = call_kwargs.kwargs.get("system_prompt") or call_kwargs.args[0]
        assert "角色甲" in system_prompt or "你是" in system_prompt

    def test_timestamp_is_float(self, session_2p: Session):
        t = session_2p.run_turn()
        assert isinstance(t.timestamp, float)
        assert t.timestamp > 0


# ------------------------------------------------------------------
# inject_event tests
# ------------------------------------------------------------------

class TestInjectEvent:
    def test_inject_adds_to_history(self, session_2p: Session):
        session_2p.inject_event("突發事件：地震發生")
        assert len(session_2p.history) == 1

    def test_inject_persona_id_is_event(self, session_2p: Session):
        record = session_2p.inject_event("突發事件")
        assert record.persona_id == "[EVENT]"

    def test_inject_content_preserved(self, session_2p: Session):
        record = session_2p.inject_event("重大事件：核爆炸")
        assert record.content == "重大事件：核爆炸"

    def test_inject_role_label(self, session_2p: Session):
        record = session_2p.inject_event("test event")
        assert record.role_label == "[事件]"

    def test_inject_does_not_count_as_real_turn(self, session_2p: Session):
        session_2p.inject_event("event 1")
        session_2p.inject_event("event 2")
        real = [t for t in session_2p.history if t.persona_id != "[EVENT]"]
        assert len(real) == 0


# ------------------------------------------------------------------
# run (full simulation) tests
# ------------------------------------------------------------------

class TestRun:
    def test_run_stops_at_max_turns(self, session_2p: Session):
        history = session_2p.run(max_turns=3)
        real = [t for t in history if t.persona_id != "[EVENT]"]
        assert len(real) == 3

    def test_run_uses_scenario_max_when_none(self):
        scenario = _make_scenario(max_turns=2)
        personas = {
            "persona-a": _make_persona("persona-a", "甲"),
            "persona-b": _make_persona("persona-b", "乙"),
        }
        session = Session(scenario=scenario, llm_client=_make_mock_llm(), personas=personas)
        history = session.run()
        real = [t for t in history if t.persona_id != "[EVENT]"]
        assert len(real) == 2

    def test_run_returns_all_history(self, session_2p: Session):
        session_2p.inject_event("event before run")
        history = session_2p.run(max_turns=2)
        # Should include the pre-injected event + 2 real turns
        assert len([t for t in history if t.persona_id != "[EVENT]"]) == 2
        assert any(t.persona_id == "[EVENT]" for t in history)

    def test_run_max_turns_override(self, session_2p: Session):
        # Scenario max is 4, override with 1
        history = session_2p.run(max_turns=1)
        real = [t for t in history if t.persona_id != "[EVENT]"]
        assert len(real) == 1

    def test_consecutive_runs_accumulate(self, session_2p: Session):
        session_2p.run(max_turns=2)
        initial_count = len([t for t in session_2p.history if t.persona_id != "[EVENT]"])
        assert initial_count == 2
