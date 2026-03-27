"""Session management and simulation routes."""

from __future__ import annotations

import json as _json
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from engine.analyzer import SessionAnalyzer
from engine.session import Session, TurnRecord
from storage.session_store import SessionRecord

router = APIRouter(prefix="/sessions", tags=["sessions"])


# ------------------------------------------------------------------
# Request / Response schemas
# ------------------------------------------------------------------

class CreateSessionRequest(BaseModel):
    scenario_id: str
    metadata: dict = {}


class RunRequest(BaseModel):
    max_turns: Optional[int] = None


class InjectEventRequest(BaseModel):
    event: str


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _persona_store(request: Request):
    return request.app.state.persona_store


def _scenario_store(request: Request):
    return request.app.state.scenario_store


def _session_store(request: Request):
    return request.app.state.session_store


def _llm(request: Request):
    return request.app.state.llm_client


def _build_session(request: Request, scenario_id: str) -> Session:
    """Load scenario and personas, construct a Session object."""
    scenario_store = _scenario_store(request)
    persona_store = _persona_store(request)

    try:
        scenario = scenario_store.get(scenario_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found.")

    personas = {}
    for pid in scenario.personas:
        try:
            personas[pid] = persona_store.get(pid)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Persona '{pid}' not found.")

    return Session(scenario=scenario, llm_client=_llm(request), personas=personas)


def _load_session_obj(request: Request, session_id: str) -> tuple[Session, SessionRecord]:
    """Reconstruct a Session from its stored record."""
    session_store = _session_store(request)
    try:
        record = session_store.get(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    session = _build_session(request, record.scenario_id)
    session.id = record.id
    session.history = list(record.turn_history)
    # Restore moderator round-robin state
    real_turns = [t for t in session.history if t.persona_id != "[EVENT]"]
    session.moderator._round_robin_idx = len(real_turns)
    return session, record


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@router.post("", response_model=SessionRecord, status_code=201)
async def create_session(body: CreateSessionRequest, request: Request):
    """Create a new session (does not start simulation)."""
    session = _build_session(request, body.scenario_id)
    record = SessionRecord(
        id=session.id,
        scenario_id=body.scenario_id,
        turn_history=[],
        created_at=time.time(),
        metadata=body.metadata,
    )
    _session_store(request).save(record)
    return record


@router.get("", response_model=list[SessionRecord])
async def list_sessions(request: Request):
    """List all sessions."""
    return _session_store(request).list_all()


@router.get("/{session_id}", response_model=SessionRecord)
async def get_session(session_id: str, request: Request):
    """Get a session by ID."""
    try:
        return _session_store(request).get(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")


@router.post("/{session_id}/turn")
async def execute_turn(session_id: str, request: Request):
    """Execute a single simulation turn, streamed as SSE.

    SSE event types:
      turn_start  — {persona_id, role_label}
      think       — {text}  (full <think> content, collapsed in UI)
      chunk       — {text}  (incremental response text)
      event       — {text}  (injected context event)
      done        — {turn}  (full TurnRecord JSON)
      session_end — {}      (emitted when max_turns reached)
    """
    session, record = _load_session_obj(request, session_id)
    if record.completed:
        raise HTTPException(status_code=400, detail="Session is already completed.")

    store = _session_store(request)

    def generate():
        for event_type, data in session.run_turn_stream():
            if event_type == "turn_start":
                payload = {"type": "turn_start", **data}
            elif event_type == "think":
                payload = {"type": "think", "text": data}
            elif event_type == "chunk":
                payload = {"type": "chunk", "text": data}
            elif event_type == "event":
                payload = {"type": "event", "text": data}
            elif event_type == "done":
                payload = {"type": "done", "turn": data.model_dump()}
            else:
                continue
            yield f"data: {_json.dumps(payload, ensure_ascii=False)}\n\n"

        store.update_history(session_id, session.history)
        if session.moderator.should_terminate(session.history):
            store.mark_completed(session_id)
            yield f"data: {_json.dumps({'type': 'session_end'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")





@router.post("/{session_id}/run")
async def run_session(session_id: str, body: RunRequest, request: Request):
    """Run the full simulation, streaming every turn as SSE (same format as /turn).

    Supports resume: if the session has existing history (e.g. after a pause),
    continues from where it left off.
    """
    session, record = _load_session_obj(request, session_id)
    if record.completed:
        raise HTTPException(status_code=400, detail="Session is already completed.")

    store = _session_store(request)
    effective_max = (
        body.max_turns if body.max_turns is not None
        else session.scenario.rules.max_turns
    )

    def generate():
        real_turns = len([t for t in session.history if t.persona_id != "[EVENT]"])
        while real_turns < effective_max:
            if session.moderator.should_terminate(session.history):
                break
            for event_type, data in session.run_turn_stream():
                if event_type == "turn_start":
                    payload = {"type": "turn_start", **data}
                elif event_type == "think":
                    payload = {"type": "think", "text": data}
                elif event_type == "chunk":
                    payload = {"type": "chunk", "text": data}
                elif event_type == "event":
                    payload = {"type": "event", "text": data}
                elif event_type == "done":
                    payload = {"type": "done", "turn": data.model_dump()}
                    real_turns += 1
                    store.update_history(session_id, session.history)  # persist after each turn
                else:
                    continue
                yield f"data: {_json.dumps(payload, ensure_ascii=False)}\n\n"

        store.mark_completed(session_id)
        yield f"data: {_json.dumps({'type': 'session_end'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/{session_id}/stop", status_code=204)
async def stop_session(session_id: str, request: Request):
    """Mark a session as completed immediately (called when user hits Stop)."""
    store = _session_store(request)
    try:
        store.mark_completed(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")


@router.post("/{session_id}/inject", response_model=TurnRecord)
async def inject_event(session_id: str, body: InjectEventRequest, request: Request):
    """Inject an event into the simulation."""
    session, record = _load_session_obj(request, session_id)
    if record.completed:
        raise HTTPException(status_code=400, detail="Session is already completed.")

    turn = session.inject_event(body.event)
    _session_store(request).update_history(session_id, session.history)
    return turn


@router.get("/{session_id}/analyze")
async def analyze_session(session_id: str, request: Request):
    """Return full analysis of a session."""
    try:
        record = _session_store(request).get(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    # Load personas for stance timeline
    try:
        scenario = _scenario_store(request).get(record.scenario_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Scenario '{record.scenario_id}' not found.")

    personas = {}
    for pid in scenario.personas:
        try:
            personas[pid] = _persona_store(request).get(pid)
        except FileNotFoundError:
            pass

    analyzer = SessionAnalyzer(llm_client=_llm(request))
    return analyzer.full_analysis(record.turn_history, personas)
