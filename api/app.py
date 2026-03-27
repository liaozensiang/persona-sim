"""FastAPI application factory."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import personas, scenarios, sessions
from llm.vllm_client import VLLMClient
from storage.persona_store import PersonaStore
from storage.scenario_store import ScenarioStore
from storage.session_store import SessionStore

_UI_DIR = Path(__file__).parent.parent / "ui"


def create_app(
    vllm_base_url: str | None = None,
    vllm_model: str | None = None,
    data_dir: str = "data",
) -> FastAPI:
    """Create and configure the FastAPI application."""

    app = FastAPI(
        title="Persona Simulation Engine",
        description="TRPG-style multi-agent persona role-play simulation API.",
        version="0.1.0",
    )

    # ------------------------------------------------------------------
    # Shared state
    # ------------------------------------------------------------------
    base_url = vllm_base_url or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    model = vllm_model or os.getenv("VLLM_MODEL", "llama3")

    app.state.llm_client = VLLMClient(base_url=base_url, model=model)
    app.state.persona_store = PersonaStore(data_dir=f"{data_dir}/personas")
    app.state.scenario_store = ScenarioStore(data_dir=f"{data_dir}/scenarios")
    app.state.session_store = SessionStore(data_dir=f"{data_dir}/sessions")

    # ------------------------------------------------------------------
    # API routers (all under /api/*)
    # ------------------------------------------------------------------
    app.include_router(personas.router, prefix="/api")
    app.include_router(scenarios.router, prefix="/api")
    app.include_router(sessions.router, prefix="/api")

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model, "base_url": base_url}

    # ------------------------------------------------------------------
    # Static UI
    # ------------------------------------------------------------------
    if _UI_DIR.exists():
        app.mount("/ui", StaticFiles(directory=str(_UI_DIR)), name="ui")

    @app.get("/")
    async def root():
        index = _UI_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"status": "ok", "docs": "/docs"}

    return app


# Default app instance (used by uvicorn)
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.app:app", host="0.0.0.0", port=8080, reload=True)
