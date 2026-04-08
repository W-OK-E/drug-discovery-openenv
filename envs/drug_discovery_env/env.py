"""
env.py
======
Core DrugDiscoveryEnv environment.
Implements OpenEnv spec: reset(), step(), state(), close().
Designed to be instantiated per-request (stateless server) or used directly.
"""

from __future__ import annotations
import uuid
from typing import Optional, List, Dict, Any

from .models import (
    DrugDiscoveryAction,
    DrugDiscoveryObservation,
    LipinskiDetails,
    StepResult,
    ResetResult,
    StateResult,
)
from .tasks import get_task, Task, REFERENCE_DRUG_SMILES
from .molecule_utils import extract_smiles, full_molecule_report


class DrugDiscoveryEnv:
    """
    DrugDiscoveryEnv — OpenEnv-compliant RL environment for drug discovery.

    The agent iteratively proposes molecules (as SMILES strings embedded in text).
    The environment evaluates each molecule for drug-likeness properties and
    returns structured observations + scalar rewards.
    """

    def __init__(self, task_name: str = "qed-optimization"):
        self.task: Task = get_task(task_name)
        self._episode_id: str = ""
        self._step_number: int = 0
        self._done: bool = False
        self._best_qed: float = 0.0
        self._best_score: float = 0.0
        self._best_smiles: str = ""
        self._all_smiles: List[str] = []
        self._history: List[Dict[str, Any]] = []
        self._cumulative_reward: float = 0.0
        self._last_obs: Optional[DrugDiscoveryObservation] = None

    # ------------------------------------------------------------------
    # OpenEnv API
    # ------------------------------------------------------------------

    def reset(self, task_name: Optional[str] = None) -> ResetResult:
        """Reset the environment for a new episode."""
        if task_name is not None:
            self.task = get_task(task_name)

        self._episode_id = str(uuid.uuid4())[:8]
        self._step_number = 0
        self._done = False
        self._best_qed = 0.0
        self._best_score = 0.0
        self._best_smiles = ""
        self._all_smiles = []
        self._history = []
        self._cumulative_reward = 0.0

        obs = self._make_initial_observation()
        self._last_obs = obs
        return ResetResult(observation=obs, info={"episode_id": self._episode_id})

    def step(self, action: DrugDiscoveryAction) -> StepResult:
        """Process one agent action and return (observation, reward, done, info)."""
        if self._done:
            # Episode already finished — return last obs with 0 reward
            return StepResult(
                observation=self._last_obs,
                reward=0.0,
                done=True,
                info={"warning": "Episode already done. Call reset()."},
            )

        self._step_number += 1

        # Parse SMILES from agent message
        smiles = extract_smiles(action.message)
        if smiles is None:
            # No parseable SMILES found — penalize slightly, continue
            obs = self._make_observation(
                smiles="",
                report={"valid": False, "qed": 0.0, "sa_score": 10.0,
                        "lipinski": {"violations": 4, "passes": False, "rules": {}, "values": {}},
                        "novelty": 0.0},
                reward=0.0,
            )
            self._last_obs = obs
            return StepResult(
                observation=obs,
                reward=0.0,
                done=False,
                info={"error": "No valid SMILES found in message. Use [SMILES: ...] format."},
            )

        # Track proposed SMILES
        self._all_smiles.append(smiles)

        # Compute molecular properties
        report = full_molecule_report(smiles, reference_smiles=REFERENCE_DRUG_SMILES)

        # Grade with task-specific grader
        reward = self.task.grade(report, self._step_number, self._history)
        self._cumulative_reward += reward

        # Update bests
        if report["valid"]:
            if report["qed"] > self._best_qed:
                self._best_qed = report["qed"]
            if reward > self._best_score:
                self._best_score = reward
                self._best_smiles = smiles

        # Record history
        self._history.append({
            "step": self._step_number,
            "smiles": smiles,
            "reward": reward,
            "report": report,
        })

        # Check termination
        self._done = (
            self.task.is_done(report, self._step_number, self._cumulative_reward)
            or self._step_number >= self.task.max_steps
        )

        obs = self._make_observation(smiles=smiles, report=report, reward=reward)
        self._last_obs = obs

        return StepResult(
            observation=obs,
            reward=reward,
            done=self._done,
            info={
                "episode_id": self._episode_id,
                "canonical_smiles": report.get("canonical_smiles", ""),
                "molecule_valid": report["valid"],
                "steps_remaining": max(0, self.task.max_steps - self._step_number),
            },
        )

    def state(self) -> StateResult:
        """Return full internal state snapshot."""
        return StateResult(
            task_name=self.task.name,
            step_number=self._step_number,
            max_steps=self.task.max_steps,
            done=self._done,
            best_score_so_far=self._best_score,
            best_qed_so_far=self._best_qed,
            best_smiles_so_far=self._best_smiles,
            all_proposed_smiles=list(self._all_smiles),
            cumulative_reward=self._cumulative_reward,
            episode_id=self._episode_id,
        )

    def close(self) -> None:
        """Cleanup (no-op for this env, required by spec)."""
        pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_initial_observation(self) -> DrugDiscoveryObservation:
        prompt = self._build_prompt()
        return DrugDiscoveryObservation(
            task_name=self.task.name,
            step_number=0,
            last_smiles="",
            last_valid=False,
            qed_score=0.0,
            sa_score=10.0,
            lipinski_violations=4,
            lipinski_details=LipinskiDetails(),
            novelty_score=1.0,
            best_qed_so_far=0.0,
            best_score_so_far=0.0,
            feedback="Episode started. Propose your first molecule!",
            prompt=prompt,
            messages=[{"role": "system", "content": self.task.system_prompt}],
        )

    def _make_observation(
        self,
        smiles: str,
        report: Dict[str, Any],
        reward: float,
    ) -> DrugDiscoveryObservation:
        feedback = self.task.feedback(report)
        lip = report.get("lipinski", {})
        lip_details = LipinskiDetails(
            violations=lip.get("violations", 4),
            passes=lip.get("passes", False),
            rules=lip.get("rules", {}),
            values={k: float(v) for k, v in lip.get("values", {}).items()},
        )

        messages = [
            {"role": "system", "content": self.task.system_prompt},
            {"role": "assistant", "content": f"[SMILES: {smiles}]" if smiles else "(no SMILES)"},
            {"role": "environment", "content": feedback},
        ]

        return DrugDiscoveryObservation(
            task_name=self.task.name,
            step_number=self._step_number,
            last_smiles=smiles,
            last_valid=report.get("valid", False),
            qed_score=float(report.get("qed", 0.0)),
            sa_score=float(min(max(report.get("sa_score", 10.0), 1.0), 10.0)),
            lipinski_violations=lip.get("violations", 4),
            lipinski_details=lip_details,
            novelty_score=float(report.get("novelty", 1.0)),
            best_qed_so_far=self._best_qed,
            best_score_so_far=self._best_score,
            feedback=feedback,
            prompt=self._build_prompt(),
            messages=messages,
        )

    def _build_prompt(self) -> str:
        return (
            f"Task: {self.task.name}\n"
            f"Description: {self.task.description}\n"
            f"Step: {self._step_number}/{self.task.max_steps}\n"
            f"Best score so far: {self._best_score:.4f}\n"
            f"Best QED so far: {self._best_qed:.4f}\n\n"
            f"{self.task.system_prompt}"
        )