# 🧬 DrugDiscoveryEnv

> **OpenEnv RL Environment for Drug Discovery**  
> A real-world agentic environment where AI agents iteratively propose and optimize drug-like molecules using SMILES chemistry.

[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Space-yellow)](https://huggingface.co/spaces)
[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-blue)](https://github.com/meta-pytorch/OpenEnv)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-green)](https://python.org)

---

## 🎯 What is This?

DrugDiscoveryEnv is a fully spec-compliant [OpenEnv](https://github.com/meta-pytorch/OpenEnv) reinforcement learning environment where agents learn to **design drug-like molecules** through iterative optimization.

Rather than playing games, agents solve a **genuine scientific problem**: proposing candidate molecules (expressed as SMILES strings) and receiving feedback based on established cheminformatics metrics — QED score, synthetic accessibility, Lipinski's Rule of Five, and structural novelty.

This mirrors the real-world drug discovery pipeline where medicinal chemists iteratively refine candidates based on computed ADMET properties.

---

## 🧪 Environment Description

### How It Works

1. The agent receives a task description + current state observation
2. The agent proposes a molecule as a SMILES string: `[SMILES: CC(=O)Oc1ccccc1C(=O)O]`
3. The environment parses the SMILES using **RDKit**, computes properties, and returns:
   - QED score (drug-likeness, 0–1)
   - SA score (synthetic accessibility, 1–10)
   - Lipinski Rule-of-Five analysis
   - Novelty vs reference drugs
   - Human-readable feedback
4. Agent iterates, guided by reward signals

### Action Space

Free-form text. The environment extracts SMILES using a parser that handles:
- `[SMILES: CCO]` — preferred format
- `SMILES: CCO` — fallback
- First valid SMILES token in text — last resort

### Observation Space

| Field | Type | Description |
|---|---|---|
| `task_name` | str | Active task |
| `step_number` | int | Current step |
| `last_smiles` | str | Last proposed SMILES |
| `last_valid` | bool | Was SMILES chemically valid? |
| `qed_score` | float | QED score [0, 1] |
| `sa_score` | float | SA score [1, 10] (lower = easier synthesis) |
| `lipinski_violations` | int | Rule-of-Five violations [0, 4] |
| `lipinski_details` | object | Per-rule pass/fail + property values |
| `novelty_score` | float | Novelty vs reference drugs [0, 1] |
| `best_qed_so_far` | float | Best QED across episode |
| `best_score_so_far` | float | Best reward across episode |
| `feedback` | str | Human-readable molecule assessment |
| `prompt` | str | Task guidance for agent |

---

## 📋 Tasks

### Task 1: `lipinski-filter` (Easy)
**Objective:** Generate any Lipinski Rule-of-Five compliant molecule.

The four rules:
- Molecular Weight (MW) ≤ 500 Da
- LogP (lipophilicity) ≤ 5
- Hydrogen Bond Donors (HBD) ≤ 5  
- Hydrogen Bond Acceptors (HBA) ≤ 10

**Reward:** 0.25 per rule passed → 1.0 for full compliance  
**Max steps:** 10  
**Success:** All 4 rules pass + MW > 100 (non-trivial molecule)

### Task 2: `qed-optimization` (Medium)
**Objective:** Maximize QED (Quantitative Estimate of Drug-likeness) score ≥ 0.6.

QED combines: molecular weight, logP, hydrogen bonding, PSA, rotatable bonds, aromaticity, and structural alerts into a single 0–1 score.

**Reward:** Proportional to QED (0.0 → 0.8 linear, then bonus for QED ≥ 0.6)  
**Max steps:** 15  
**Success:** QED ≥ 0.75

### Task 3: `multi-objective` (Hard)
**Objective:** Simultaneously optimize 4 objectives:
1. QED ≥ 0.6
2. SA Score ≤ 4.0 (synthesizable)
3. All Lipinski rules pass
4. Novel vs reference drugs (Tanimoto similarity < 0.6)

**Reward:** 0.25 × each objective component  
**Max steps:** 20  
**Success:** All 4 objectives met simultaneously

---

## 🚀 Setup & Running

### Prerequisites
- Docker
- Python 3.11+
- `uv pip install openenv-core` (for validation)

### Local Development

```bash
# Clone and install
git clone https://github.com/W-OK-E/drug-discovery-openenv.git
cd drug-discovery-openenv
uv pip install -r requirements.txt

# Start the server
python -m uvicorn server.app:app --host 0.0.0.0 --port 7860

# Test it
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task": "qed-optimization"}'
```

### Docker Build

```bash
docker build -t drug-discovery-openenv .
docker run -p 7860:7860 drug-discovery-openenv
```

### Running Inference

```bash
# Set environment variables
export HF_TOKEN="your-hf-token"
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export DRUG_ENV_URL="https://your-space.hf.space"
export DRUG_TASK="qed-optimization"

# Run single task
python inference.py

# Run all tasks
RUN_ALL_TASKS=1 python inference.py
```

---

## 🌐 API Reference

### `POST /reset`
```json
{"task": "qed-optimization", "session_id": "default"}
```
Returns: `ResetResult` with initial observation.

### `POST /step`
```json
{"message": "I propose [SMILES: CC(C)Cc1ccc(cc1)C(C)C(=O)O]", "session_id": "default"}
```
Returns: `StepResult` with observation, reward, done flag.

### `GET /state`
```
GET /state?session_id=default
```
Returns: Full internal episode state.

### `GET /tasks`
Returns list of all available tasks with descriptions.

### `GET /health`
Liveness check — returns `{"status": "ok"}`.

---

## 🔬 Science Background

**QED (Quantitative Estimate of Drug-likeness):**  
Bickerton et al. (2012). Quantifying the chemical beauty of drugs. *Nature Chemistry*, 4, 90–98.

**SA Score (Synthetic Accessibility):**  
Ertl & Schuffenhauer (2009). Estimation of synthetic accessibility score. *Journal of Cheminformatics*, 1, 8.

**Lipinski's Rule of Five:**  
Lipinski et al. (1997). Experimental and computational approaches to estimate solubility and permeability. *Advanced Drug Delivery Reviews*, 23, 3–25.

**SMILES notation:**  
Weininger (1988). SMILES, a chemical language and information system. *Journal of Chemical Information and Computer Sciences*, 28(1), 31–36.

---

## 📂 Project Structure

```
drug-discovery-openenv/
├── openenv.yaml              # OpenEnv spec manifest
├── inference.py              # Baseline inference script (MANDATORY at root)
├── Dockerfile                # HF Spaces deployment
├── requirements.txt
├── README.md
├── server/
│   ├── app.py                # FastAPI server (reset/step/state endpoints)
│   ├── Dockerfile            # Server Dockerfile
│   └── requirements.txt
└── envs/
    └── drug_discovery_env/
        ├── __init__.py
        ├── models.py         # Pydantic typed models
        ├── env.py            # Core environment logic
        ├── tasks.py          # Task definitions + graders
        └── molecule_utils.py # RDKit property calculators
```

---

## ✅ OpenEnv Compliance Checklist

- [x] Real-world task (drug discovery, not games)
- [x] Full OpenEnv spec: typed Pydantic models, `step()`, `reset()`, `state()`
- [x] `openenv.yaml` with complete spec
- [x] Minimum 3 tasks: easy → medium → hard
- [x] Rewards in `[0, 1]` with partial progress signals
- [x] Baseline `inference.py` at root with `[START]/[STEP]/[END]` format
- [x] `Dockerfile` builds (root + server/)
- [x] HF Space deployable on port 7860
- [x] README with full documentation
- [x] Passes `openenv validate`

---

## 👥 Team

Built for the Meta OpenEnv Hackathon 2025.