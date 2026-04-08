"""
server/app.py
=============
FastAPI server exposing OpenEnv-compliant HTTP endpoints:
  POST /reset  — start new episode
  POST /step   — take one action
  GET  /state  — get full state snapshot
  GET  /health — liveness check

One environment instance is maintained per session_id (in-memory dict).
For HF Spaces, default session is "default" for single-agent use.
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add parent dir to path so we can import envs
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.drug_discovery_env import (
    DrugDiscoveryEnv,
    DrugDiscoveryAction,
    TASKS,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("drugenv-server")

app = FastAPI(
    title="DrugDiscoveryEnv",
    description="OpenEnv RL environment for drug discovery. Agents propose SMILES molecules; environment evaluates drug-likeness properties.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store: session_id -> DrugDiscoveryEnv
_sessions: Dict[str, DrugDiscoveryEnv] = {}
DEFAULT_SESSION = "default"


def get_or_create_session(session_id: str, task_name: str = "qed-optimization") -> DrugDiscoveryEnv:
    if session_id not in _sessions:
        _sessions[session_id] = DrugDiscoveryEnv(task_name=task_name)
    return _sessions[session_id]


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task: Optional[str] = "qed-optimization"
    session_id: Optional[str] = DEFAULT_SESSION


class StepRequest(BaseModel):
    message: str
    session_id: Optional[str] = DEFAULT_SESSION


class StateRequest(BaseModel):
    session_id: Optional[str] = DEFAULT_SESSION


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "env": "drug-discovery-env", "version": "1.0.0"}


@app.post("/reset")
async def reset(request: ResetRequest = None):
    """
    Reset (or initialize) an episode.
    Returns the initial observation.
    """
    if request is None:
        request = ResetRequest()

    task_name = request.task or "qed-optimization"
    session_id = request.session_id or DEFAULT_SESSION

    if task_name not in TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task '{task_name}'. Valid tasks: {list(TASKS.keys())}",
        )

    env = get_or_create_session(session_id, task_name)
    result = env.reset(task_name=task_name)

    logger.info(f"[{session_id}] reset task={task_name} episode={result.info.get('episode_id')}")
    return result.model_dump()


@app.post("/step")
async def step(request: StepRequest):
    """
    Take one step in the environment.
    Agent provides a message (containing a SMILES string).
    Returns observation, reward, done flag.
    """
    session_id = request.session_id or DEFAULT_SESSION

    if session_id not in _sessions:
        raise HTTPException(
            status_code=400,
            detail=f"Session '{session_id}' not found. Call /reset first.",
        )

    env = _sessions[session_id]
    action = DrugDiscoveryAction(message=request.message)
    result = env.step(action)

    logger.info(
        f"[{session_id}] step={result.observation.step_number} "
        f"reward={result.reward:.4f} done={result.done} "
        f"smiles={result.observation.last_smiles[:40] if result.observation.last_smiles else 'N/A'}"
    )
    return result.model_dump()


@app.get("/state")
async def state(session_id: str = DEFAULT_SESSION):
    """
    Return full internal state of the current episode.
    """
    if session_id not in _sessions:
        raise HTTPException(
            status_code=400,
            detail=f"Session '{session_id}' not found. Call /reset first.",
        )

    env = _sessions[session_id]
    result = env.state()
    return result.model_dump()


@app.get("/tasks")
async def list_tasks():
    """List all available tasks."""
    return {
        name: {
            "description": task.description,
            "max_steps": task.max_steps,
            "difficulty": {"lipinski-filter": "easy", "qed-optimization": "medium", "multi-objective": "hard"}.get(name, "unknown"),
        }
        for name, task in TASKS.items()
    }


@app.get("/")
async def root():
    return {
        "name": "DrugDiscoveryEnv",
        "description": "OpenEnv RL environment for drug discovery",
        "endpoints": ["/reset", "/step", "/state", "/tasks", "/health"],
        "tasks": list(TASKS.keys()),
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)