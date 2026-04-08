"""
inference.py — DrugDiscoveryEnv Baseline Inference Script
==========================================================
MANDATORY
- Before submitting, ensure the following variables are defined in your environment:
    API_BASE_URL      The API endpoint for the LLM.
    MODEL_NAME        The model identifier to use for inference.
    HF_TOKEN          Your Hugging Face / API key.
    DRUG_ENV_URL      URL of the deployed DrugDiscoveryEnv HF Space.
    DRUG_TASK         Task name: lipinski-filter | qed-optimization | multi-objective

STDOUT FORMAT (strictly followed):
    [START] task=<task_name> env=drug-discovery model=<model_name>
    [STEP]  step=<n> action=<smiles> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

Each task returns score in [0, 1].
Runtime must be < 20 min. Runs on vcpu=2, memory=8gb.
"""

import os
import sys
import json
import textwrap
import asyncio
import aiohttp
from typing import List, Optional

from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or "your-api-key-here"
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
DRUG_ENV_URL = os.getenv("DRUG_ENV_URL", "http://localhost:7860")
DRUG_TASK = os.getenv("DRUG_TASK", "qed-optimization")
SESSION_ID = os.getenv("SESSION_ID", "inference-session")

MAX_STEPS = {
    "lipinski-filter": 10,
    "qed-optimization": 15,
    "multi-objective": 20,
}.get(DRUG_TASK, 15)

SUCCESS_SCORE_THRESHOLD = 0.5
TEMPERATURE = 0.7
MAX_TOKENS = 512


# ---------------------------------------------------------------------------
# Logging (strictly required format)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Sanitize action for single-line output
    action_clean = action.replace("\n", " ").replace("\r", "")[:120]
    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment HTTP client
# ---------------------------------------------------------------------------

class DrugEnvClient:
    """Async HTTP client for the DrugDiscoveryEnv server."""

    def __init__(self, base_url: str, session_id: str):
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *args):
        if self._session:
            await self._session.close()

    async def reset(self, task: str) -> dict:
        async with self._session.post(
            f"{self.base_url}/reset",
            json={"task": task, "session_id": self.session_id},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def step(self, message: str) -> dict:
        async with self._session.post(
            f"{self.base_url}/step",
            json={"message": message, "session_id": self.session_id},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def state(self) -> dict:
        async with self._session.get(
            f"{self.base_url}/state",
            params={"session_id": self.session_id},
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def close(self):
        if self._session:
            await self._session.close()
            self._session = None


# ---------------------------------------------------------------------------
# LLM inference
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "lipinski-filter": textwrap.dedent("""
        You are a medicinal chemist. Your job is to propose drug-like molecules
        that satisfy Lipinski's Rule of Five:
          MW <= 500, LogP <= 5, HBD <= 5, HBA <= 10

        Always respond with exactly one molecule in this format:
          [SMILES: <smiles_here>]
          Rationale: <one sentence explaining your choice>

        Good starter molecules:
        - Aspirin: CC(=O)Oc1ccccc1C(=O)O
        - Ibuprofen: CC(C)Cc1ccc(cc1)C(C)C(=O)O
        - Simple amides, carboxylic acids, phenols

        Keep molecules small (MW 150-400), add polar groups.
    """).strip(),

    "qed-optimization": textwrap.dedent("""
        You are a computational chemist optimizing for drug-likeness (QED score).
        QED range: 0-1, higher is better. Target: QED >= 0.6

        Always respond with:
          [SMILES: <smiles_here>]
          Rationale: <brief strategy note>

        High-QED strategies:
        - Use drug-like scaffolds: benzene, pyridine, piperidine, indole
        - MW sweet spot: 250-400 Da
        - Add 1-2 polar groups: -OH, -NH2, -COOH, -CN
        - Avoid reactive groups: epoxides, Michael acceptors, aldehydes
        - Keep rotatable bonds <= 8

        Example high-QED: CC(C)Cc1ccc(cc1)C(C)C(=O)O  (Ibuprofen, QED~0.73)
        Iterate based on environment feedback!
    """).strip(),

    "multi-objective": textwrap.dedent("""
        You are an expert drug designer optimizing across 4 objectives simultaneously:
        1. QED >= 0.6 (drug-likeness)
        2. SA Score <= 4.0 (easy to synthesize)
        3. Lipinski Rule-of-Five (all 4 rules)
        4. Novelty (different from aspirin, ibuprofen, caffeine, etc.)

        Score = 0.25*(qed_component) + 0.25*(sa_component) + 0.25*(lipinski) + 0.25*(novelty)

        Always respond with:
          [SMILES: <smiles_here>]
          Rationale: <explain trade-offs>

        Good scaffold ideas: indazoles, benzimidazoles, quinolines, piperazines
        Avoid: very large molecules, exotic reagents, high ring strain.
        Read the environment feedback carefully and improve iteratively!
    """).strip(),
}


def get_llm_proposal(
    client: OpenAI,
    task: str,
    observation: dict,
    step: int,
    history: List[str],
) -> str:
    """Call LLM to propose a molecule given current observation."""
    system_prompt = SYSTEM_PROMPTS.get(task, SYSTEM_PROMPTS["qed-optimization"])

    obs_text = f"""
Current step: {step}
Task: {task}
Last molecule: {observation.get('last_smiles', 'None')}
Last valid: {observation.get('last_valid', False)}
QED score: {observation.get('qed_score', 0.0):.4f}
SA score: {observation.get('sa_score', 10.0):.2f}
Lipinski violations: {observation.get('lipinski_violations', 4)}
Novelty: {observation.get('novelty_score', 1.0):.4f}
Best QED so far: {observation.get('best_qed_so_far', 0.0):.4f}
Best score so far: {observation.get('best_score_so_far', 0.0):.4f}
Feedback: {observation.get('feedback', '')}

Recent history:
{chr(10).join(history[-5:]) if history else 'None'}

Propose your next molecule. Remember: [SMILES: <smiles>]
""".strip()

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": obs_text},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        print(f"[DEBUG] LLM error: {exc}", flush=True)
        # Fallback: return a known drug-like molecule
        fallbacks = {
            "lipinski-filter": "[SMILES: CC(=O)Oc1ccccc1C(=O)O]",
            "qed-optimization": "[SMILES: CC(C)Cc1ccc(cc1)C(C)C(=O)O]",
            "multi-objective": "[SMILES: c1ccc2[nH]ccc2c1]",
        }
        return fallbacks.get(task, "[SMILES: CC(=O)Oc1ccccc1C(=O)O]")


# ---------------------------------------------------------------------------
# Main episode loop
# ---------------------------------------------------------------------------

async def run_episode(task: str) -> None:
    """Run one full episode and emit structured logs."""
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: List[str] = []

    log_start(task=task, env="drug-discovery", model=MODEL_NAME)

    async with DrugEnvClient(DRUG_ENV_URL, SESSION_ID) as env:
        try:
            # Reset environment
            reset_result = await env.reset(task=task)
            observation = reset_result.get("observation", {})

            for step in range(1, MAX_STEPS + 1):
                # Check if already done
                if reset_result.get("done", False) if step == 1 else False:
                    break

                # Get LLM proposal
                message = get_llm_proposal(client, task, observation, step, history)

                # Step environment
                try:
                    step_result = await env.step(message)
                except Exception as e:
                    log_step(step=step, action=message, reward=0.0, done=False, error=str(e))
                    rewards.append(0.0)
                    steps_taken = step
                    continue

                observation = step_result.get("observation", {})
                reward = float(step_result.get("reward", 0.0))
                done = bool(step_result.get("done", False))
                info = step_result.get("info", {})
                error = info.get("error", None)

                rewards.append(reward)
                steps_taken = step

                # Log the step
                smiles = observation.get("last_smiles", message)
                log_step(step=step, action=smiles or message, reward=reward, done=done, error=error)

                # Update history for context
                history.append(
                    f"Step {step}: {smiles[:40] if smiles else 'N/A'} -> reward={reward:.4f} qed={observation.get('qed_score', 0):.4f}"
                )

                if done:
                    break

            # Compute final score: best reward achieved (normalized already in [0,1])
            score = max(rewards) if rewards else 0.0
            success = score >= SUCCESS_SCORE_THRESHOLD

        except Exception as e:
            print(f"[DEBUG] Episode error: {e}", flush=True)
        finally:
            log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


async def main():
    tasks_to_run = os.getenv("RUN_ALL_TASKS", "")
    if tasks_to_run.lower() in ("1", "true", "yes", "all"):
        for task in ["lipinski-filter", "qed-optimization", "multi-objective"]:
            await run_episode(task)
    else:
        await run_episode(DRUG_TASK)


if __name__ == "__main__":
    asyncio.run(main())