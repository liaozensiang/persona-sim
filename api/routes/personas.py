"""Persona CRUD routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from engine.persona import Persona

router = APIRouter(prefix="/personas", tags=["personas"])


class CalibrateRequest(BaseModel):
    examples: list[dict]          # [{situation, expected_action, reasoning?}]
    max_iterations: int = 5
    save: bool = True             # persist the calibrated persona


class CalibrateResponse(BaseModel):
    persona: Persona
    log: list[dict]
    converged: bool
    iterations_run: int


def _store(request: Request):
    return request.app.state.persona_store


@router.post("", response_model=Persona, status_code=201)
async def create_persona(persona: Persona, request: Request):
    """Create a new persona."""
    store = _store(request)
    if store.exists(persona.id):
        raise HTTPException(status_code=409, detail=f"Persona '{persona.id}' already exists.")
    store.save(persona)
    return persona


@router.get("", response_model=list[Persona])
async def list_personas(request: Request):
    """List all personas."""
    return _store(request).list_all()


@router.get("/{persona_id}", response_model=Persona)
async def get_persona(persona_id: str, request: Request):
    """Get a persona by ID."""
    try:
        return _store(request).get(persona_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found.")


@router.put("/{persona_id}", response_model=Persona)
async def update_persona(persona_id: str, persona: Persona, request: Request):
    """Update (replace) an existing persona."""
    store = _store(request)
    if not store.exists(persona_id):
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found.")
    # Ensure the URL ID matches the body ID
    if persona.id != persona_id:
        raise HTTPException(status_code=400, detail="Persona ID in URL and body must match.")
    store.save(persona)
    return persona


@router.delete("/{persona_id}", status_code=204)
async def delete_persona(persona_id: str, request: Request):
    """Delete a persona."""
    deleted = _store(request).delete(persona_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found.")


@router.post("/{persona_id}/calibrate", response_model=CalibrateResponse)
async def calibrate_persona(persona_id: str, body: CalibrateRequest, request: Request):
    """Iteratively refine a persona's identity_prompt to match example behaviors."""
    store = _store(request)
    try:
        persona = store.get(persona_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_id}' not found.")

    if not body.examples:
        raise HTTPException(status_code=422, detail="At least one example is required.")

    from engine.calibrator import PersonaCalibrator
    calibrator = PersonaCalibrator(llm_client=request.app.state.llm_client)
    calibrated, log, converged = calibrator.calibrate(
        persona=persona,
        examples=body.examples,
        max_iterations=body.max_iterations,
    )

    if body.save:
        store.save(calibrated)

    return CalibrateResponse(
        persona=calibrated,
        log=log,
        converged=converged,
        iterations_run=len(log),
    )
