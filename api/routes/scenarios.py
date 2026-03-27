"""Scenario CRUD routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from engine.scenario import Scenario

router = APIRouter(prefix="/scenarios", tags=["scenarios"])


def _store(request: Request):
    return request.app.state.scenario_store


@router.post("", response_model=Scenario, status_code=201)
async def create_scenario(scenario: Scenario, request: Request):
    """Create a new scenario."""
    store = _store(request)
    if store.exists(scenario.id):
        raise HTTPException(status_code=409, detail=f"Scenario '{scenario.id}' already exists.")
    store.save(scenario)
    return scenario


@router.get("", response_model=list[Scenario])
async def list_scenarios(request: Request):
    """List all scenarios."""
    return _store(request).list_all()


@router.get("/{scenario_id}", response_model=Scenario)
async def get_scenario(scenario_id: str, request: Request):
    """Get a scenario by ID."""
    try:
        return _store(request).get(scenario_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found.")


@router.put("/{scenario_id}", response_model=Scenario)
async def update_scenario(scenario_id: str, scenario: Scenario, request: Request):
    """Update an existing scenario."""
    store = _store(request)
    if not store.exists(scenario_id):
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found.")
    if scenario.id != scenario_id:
        raise HTTPException(status_code=422, detail="Scenario ID in body must match URL.")
    store.save(scenario)
    return scenario


@router.delete("/{scenario_id}", status_code=204)
async def delete_scenario(scenario_id: str, request: Request):
    """Delete a scenario."""
    deleted = _store(request).delete(scenario_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found.")
