"""
models.py
=========
Pydantic typed models for the DrugDiscoveryEnv OpenEnv environment.
Implements the OpenEnv spec: Action, Observation, StepResult, ResetResult, StateResult.
"""

from __future__ import annotations
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class DrugDiscoveryAction(BaseModel):
    """
    Action from the agent.
    The agent proposes a molecule via free-form text (ideally containing a SMILES).
    """
    message: str = Field(
        ...,
        description=(
            "Free-form text containing a proposed molecule SMILES string. "
            "Wrap your SMILES in [SMILES: ...] for reliable parsing. "
            "Example: '[SMILES: CC(=O)Oc1ccccc1C(=O)O]'"
        )
    )


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class LipinskiDetails(BaseModel):
    violations: int = Field(0, ge=0, le=4)
    passes: bool = False
    rules: Dict[str, bool] = Field(default_factory=dict)
    values: Dict[str, float] = Field(default_factory=dict)


class DrugDiscoveryObservation(BaseModel):
    """
    Observation returned to the agent after each step or reset.
    """
    task_name: str = Field(..., description="Active task identifier")
    step_number: int = Field(0, ge=0)
    last_smiles: str = Field("", description="Last SMILES proposed by agent (empty initially)")
    last_valid: bool = Field(False, description="Was the last SMILES chemically valid?")
    qed_score: float = Field(0.0, ge=0.0, le=1.0, description="QED score of last molecule")
    sa_score: float = Field(10.0, ge=1.0, le=10.0, description="SA score (1=easy, 10=hard)")
    lipinski_violations: int = Field(4, ge=0, le=4)
    lipinski_details: LipinskiDetails = Field(default_factory=LipinskiDetails)
    novelty_score: float = Field(1.0, ge=0.0, le=1.0, description="Novelty vs reference set")
    best_qed_so_far: float = Field(0.0, ge=0.0, le=1.0)
    best_score_so_far: float = Field(0.0, ge=0.0, le=1.0)
    feedback: str = Field("", description="Human-readable feedback on last proposed molecule")
    prompt: str = Field("", description="Task description and guidance")
    messages: List[Dict[str, str]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Step/Reset/State Results
# ---------------------------------------------------------------------------

class StepResult(BaseModel):
    """Result returned from env.step()"""
    observation: DrugDiscoveryObservation
    reward: float = Field(0.0, description="Reward for this step")
    done: bool = Field(False, description="Whether the episode has ended")
    info: Dict[str, Any] = Field(default_factory=dict)


class ResetResult(BaseModel):
    """Result returned from env.reset()"""
    observation: DrugDiscoveryObservation
    info: Dict[str, Any] = Field(default_factory=dict)


class StateResult(BaseModel):
    """Result returned from env.state() — full internal state snapshot"""
    task_name: str
    step_number: int
    max_steps: int
    done: bool
    best_score_so_far: float
    best_qed_so_far: float
    best_smiles_so_far: str
    all_proposed_smiles: List[str]
    cumulative_reward: float
    episode_id: str