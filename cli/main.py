"""Typer CLI for the Persona Simulation Engine."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import typer

# Ensure project root is on sys.path when invoked directly
_root = Path(__file__).parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from engine.analyzer import SessionAnalyzer
from engine.persona import Persona
from engine.scenario import Scenario
from engine.session import Session
from llm.vllm_client import VLLMClient
from storage.persona_store import PersonaStore
from storage.scenario_store import ScenarioStore
from storage.session_store import SessionRecord, SessionStore

app = typer.Typer(name="persona-sim", help="Persona Simulation Engine CLI", no_args_is_help=True)
persona_app = typer.Typer(help="Manage personas", no_args_is_help=True)
scenario_app = typer.Typer(help="Manage scenarios", no_args_is_help=True)
session_app = typer.Typer(help="Run and manage sessions", no_args_is_help=True)

app.add_typer(persona_app, name="persona")
app.add_typer(scenario_app, name="scenario")
app.add_typer(session_app, name="session")

# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------

DATA_DIR = os.getenv("PERSONA_SIM_DATA_DIR", "data")


def _persona_store() -> PersonaStore:
    return PersonaStore(data_dir=f"{DATA_DIR}/personas")


def _scenario_store() -> ScenarioStore:
    return ScenarioStore(data_dir=f"{DATA_DIR}/scenarios")


def _session_store() -> SessionStore:
    return SessionStore(data_dir=f"{DATA_DIR}/sessions")


def _llm_client() -> VLLMClient:
    base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    model = os.getenv("VLLM_MODEL", "llama3")
    return VLLMClient(base_url=base_url, model=model)


def _print_json(obj) -> None:
    if hasattr(obj, "model_dump"):
        typer.echo(json.dumps(obj.model_dump(), ensure_ascii=False, indent=2))
    else:
        typer.echo(json.dumps(obj, ensure_ascii=False, indent=2))


# ------------------------------------------------------------------
# Persona commands
# ------------------------------------------------------------------

@persona_app.command("create")
def persona_create(
    file: Path = typer.Option(..., "--file", "-f", help="Path to persona JSON file"),
):
    """Create a persona from a JSON file."""
    if not file.exists():
        typer.echo(f"Error: file '{file}' not found.", err=True)
        raise typer.Exit(1)
    data = json.loads(file.read_text(encoding="utf-8"))
    persona = Persona.model_validate(data)
    store = _persona_store()
    if store.exists(persona.id):
        typer.echo(f"Warning: overwriting existing persona '{persona.id}'.")
    store.save(persona)
    typer.echo(f"Persona '{persona.id}' saved.")


@persona_app.command("get")
def persona_get(
    id: str = typer.Option(..., "--id", help="Persona ID"),
):
    """Get a persona by ID."""
    try:
        persona = _persona_store().get(id)
        _print_json(persona)
    except FileNotFoundError:
        typer.echo(f"Error: persona '{id}' not found.", err=True)
        raise typer.Exit(1)


@persona_app.command("list")
def persona_list():
    """List all personas."""
    personas = _persona_store().list_all()
    if not personas:
        typer.echo("No personas found.")
        return
    for p in personas:
        typer.echo(f"  {p.id:30s}  {p.name}  [{p.persona_type}]")


# ------------------------------------------------------------------
# Scenario commands
# ------------------------------------------------------------------

@scenario_app.command("create")
def scenario_create(
    file: Path = typer.Option(..., "--file", "-f", help="Path to scenario JSON file"),
):
    """Create a scenario from a JSON file."""
    if not file.exists():
        typer.echo(f"Error: file '{file}' not found.", err=True)
        raise typer.Exit(1)
    data = json.loads(file.read_text(encoding="utf-8"))
    scenario = Scenario.model_validate(data)
    store = _scenario_store()
    if store.exists(scenario.id):
        typer.echo(f"Warning: overwriting existing scenario '{scenario.id}'.")
    store.save(scenario)
    typer.echo(f"Scenario '{scenario.id}' saved.")


@scenario_app.command("list")
def scenario_list():
    """List all scenarios."""
    scenarios = _scenario_store().list_all()
    if not scenarios:
        typer.echo("No scenarios found.")
        return
    for s in scenarios:
        typer.echo(f"  {s.id:30s}  {s.title}  [max_turns={s.rules.max_turns}]")


@scenario_app.command("get")
def scenario_get(
    id: str = typer.Option(..., "--id", help="Scenario ID"),
):
    """Get a scenario by ID."""
    try:
        scenario = _scenario_store().get(id)
        _print_json(scenario)
    except FileNotFoundError:
        typer.echo(f"Error: scenario '{id}' not found.", err=True)
        raise typer.Exit(1)


# ------------------------------------------------------------------
# Session commands
# ------------------------------------------------------------------

@session_app.command("run")
def session_run(
    scenario_id: str = typer.Option(..., "--scenario-id", help="Scenario ID to run"),
    max_turns: Optional[int] = typer.Option(None, "--max-turns", help="Override max turns"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Save transcript to file"),
):
    """Run a full simulation and print the transcript."""
    scenario_store = _scenario_store()
    persona_store = _persona_store()
    session_store = _session_store()

    try:
        scenario = scenario_store.get(scenario_id)
    except FileNotFoundError:
        typer.echo(f"Error: scenario '{scenario_id}' not found.", err=True)
        raise typer.Exit(1)

    personas = {}
    for pid in scenario.personas:
        try:
            personas[pid] = persona_store.get(pid)
        except FileNotFoundError:
            typer.echo(f"Error: persona '{pid}' not found.", err=True)
            raise typer.Exit(1)

    llm = _llm_client()
    session = Session(scenario=scenario, llm_client=llm, personas=personas)

    typer.echo(f"Starting simulation: {scenario.title}")
    typer.echo(f"Session ID: {session.id}")
    typer.echo("=" * 60)

    history = session.run(max_turns=max_turns)

    for turn in history:
        typer.echo(f"\n[Turn {turn.turn_id}] {turn.role_label}")
        typer.echo("-" * 40)
        typer.echo(turn.content)

    # Persist the session
    record = SessionRecord(
        id=session.id,
        scenario_id=scenario_id,
        history=history,
        completed=True,
    )
    session_store.save(record)
    typer.echo(f"\n\nSimulation complete. Session saved: {session.id}")

    if output:
        transcript_lines = []
        for turn in history:
            transcript_lines.append(f"[Turn {turn.turn_id}] {turn.role_label}")
            transcript_lines.append(turn.content)
            transcript_lines.append("")
        output.write_text("\n".join(transcript_lines), encoding="utf-8")
        typer.echo(f"Transcript saved to: {output}")


@session_app.command("interactive")
def session_interactive(
    scenario_id: str = typer.Option(..., "--scenario-id", help="Scenario ID"),
):
    """Run a simulation interactively, turn by turn."""
    scenario_store = _scenario_store()
    persona_store = _persona_store()
    session_store = _session_store()

    try:
        scenario = scenario_store.get(scenario_id)
    except FileNotFoundError:
        typer.echo(f"Error: scenario '{scenario_id}' not found.", err=True)
        raise typer.Exit(1)

    personas = {}
    for pid in scenario.personas:
        try:
            personas[pid] = persona_store.get(pid)
        except FileNotFoundError:
            typer.echo(f"Error: persona '{pid}' not found.", err=True)
            raise typer.Exit(1)

    llm = _llm_client()
    session = Session(scenario=scenario, llm_client=llm, personas=personas)

    typer.echo(f"Interactive simulation: {scenario.title}")
    typer.echo(f"Session ID: {session.id}")
    typer.echo("Commands: [enter] = next turn | 'inject: <text>' = inject event | 'quit' = stop")
    typer.echo("=" * 60)

    while not session.moderator.should_terminate(session.history):
        cmd = typer.prompt("\n> Action", default="").strip()

        if cmd.lower() in ("quit", "q", "exit"):
            break
        elif cmd.lower().startswith("inject:"):
            event_text = cmd[7:].strip()
            turn = session.inject_event(event_text)
            typer.echo(f"[EVENT INJECTED] {turn.content}")
        else:
            turn = session.run_turn()
            typer.echo(f"\n[Turn {turn.turn_id}] {turn.role_label}")
            typer.echo("-" * 40)
            typer.echo(turn.content)

    record = SessionRecord(
        id=session.id,
        scenario_id=scenario_id,
        history=session.history,
        completed=True,
    )
    session_store.save(record)
    typer.echo(f"\nSession complete. Saved: {session.id}")


# ------------------------------------------------------------------
# Analyze command (top-level)
# ------------------------------------------------------------------

@app.command("analyze")
def analyze(
    session_id: str = typer.Option(..., "--session-id", help="Session ID to analyze"),
):
    """Analyze a completed simulation session."""
    session_store = _session_store()
    scenario_store = _scenario_store()
    persona_store = _persona_store()

    try:
        record = session_store.get(session_id)
    except FileNotFoundError:
        typer.echo(f"Error: session '{session_id}' not found.", err=True)
        raise typer.Exit(1)

    try:
        scenario = scenario_store.get(record.scenario_id)
    except FileNotFoundError:
        typer.echo(f"Error: scenario '{record.scenario_id}' not found.", err=True)
        raise typer.Exit(1)

    personas = {}
    for pid in scenario.personas:
        try:
            personas[pid] = persona_store.get(pid)
        except FileNotFoundError:
            pass

    llm = _llm_client()
    analyzer = SessionAnalyzer(llm_client=llm)
    result = analyzer.full_analysis(record.history, personas)

    typer.echo("\n=== SESSION ANALYSIS ===\n")
    typer.echo("## Summary")
    typer.echo(result["summary"])
    typer.echo("\n## Decisions")
    typer.echo(json.dumps(result["decisions"], ensure_ascii=False, indent=2))
    typer.echo("\n## Statistics")
    typer.echo(json.dumps(result["statistics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
