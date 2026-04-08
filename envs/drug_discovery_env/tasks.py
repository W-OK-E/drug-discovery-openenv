"""
tasks.py
========
Task definitions for DrugDiscoveryEnv.
Three tasks graded easy → medium → hard, each with:
  - A system prompt for the agent
  - A grader function returning score in [0, 1]
  - Partial reward computation per step
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from .molecule_utils import full_molecule_report

# ---------------------------------------------------------------------------
# Reference molecules (known drugs used for novelty comparison in hard task)
# ---------------------------------------------------------------------------

REFERENCE_DRUG_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",          # Aspirin
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",  # Testosterone
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",   # Caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",     # Ibuprofen
    "OC(=O)c1ccc(N)cc1",               # PABA
    "O=C(O)c1ccccc1O",                 # Salicylic acid
    "CC(O)=O",                         # Acetic acid
    "NCCc1ccc(O)c(O)c1",              # Dopamine
    "NCCC1=CC(=C(C=C1)O)O",           # Dopamine alt
    "OC(=O)CCCC(=O)O",               # Glutaric acid
    "c1ccc2ccccc2c1",                  # Naphthalene
    "O=C(O)c1ccncc1",                  # Nicotinic acid
    "CC(N)Cc1ccccc1",                  # Amphetamine
    "O=C(O)CCC(N)C(=O)O",            # Glutamic acid
    "O=C(O)CCCC(N)C(=O)O",           # Lysine-like
]


# ---------------------------------------------------------------------------
# Task dataclass
# ---------------------------------------------------------------------------

@dataclass
class Task:
    name: str
    description: str
    max_steps: int
    system_prompt: str

    def grade(self, report: Dict[str, Any], step: int, history: List[Dict]) -> float:
        """Compute per-step reward. Must return float in [0, 1]."""
        raise NotImplementedError

    def is_done(self, report: Dict[str, Any], step: int, cumulative_reward: float) -> bool:
        """Whether episode should terminate."""
        raise NotImplementedError

    def feedback(self, report: Dict[str, Any]) -> str:
        """Human-readable feedback string for the observation."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Task 1: Lipinski Filter (Easy)
# ---------------------------------------------------------------------------

class LipinskiFilterTask(Task):
    name = "lipinski-filter"
    description = (
        "Generate a drug-like molecule that satisfies Lipinski's Rule of Five. "
        "All four rules must pass: MW ≤ 500, LogP ≤ 5, HBD ≤ 5, HBA ≤ 10."
    )
    max_steps = 10
    system_prompt = """You are a medicinal chemist designing drug-like molecules.

TASK: Propose a molecule that satisfies Lipinski's Rule of Five:
  1. Molecular Weight (MW) ≤ 500 Da
  2. LogP (lipophilicity) ≤ 5
  3. Hydrogen Bond Donors (HBD) ≤ 5
  4. Hydrogen Bond Acceptors (HBA) ≤ 10

RESPONSE FORMAT: Always include your proposed molecule as:
  [SMILES: <your_smiles_here>]

TIPS:
- Simple drug-like molecules like aspirin (CC(=O)Oc1ccccc1C(=O)O) pass all rules
- Avoid very large molecules (MW > 500)
- Avoid very hydrophobic molecules (too many aromatic rings without polar groups)
- Add polar groups like -OH, -NH2, -COOH to improve HBD/HBA balance

SCORING: Each rule you satisfy gives partial credit. All 4 rules = full score.
"""

    def grade(self, report: Dict[str, Any], step: int, history: List[Dict]) -> float:
        if not report["valid"]:
            return 0.0
        lip = report["lipinski"]
        # 0.25 per rule passed
        rules_passed = sum(1 for v in lip["rules"].values() if v)
        score = rules_passed / 4.0
        # Bonus: if all pass AND molecule is non-trivial (MW > 100)
        mw = lip["values"].get("MW", 0)
        if lip["passes"] and mw > 100:
            score = min(score + 0.1, 1.0)
        return round(score, 4)

    def is_done(self, report: Dict[str, Any], step: int, cumulative_reward: float) -> bool:
        if not report["valid"]:
            return False
        return report["lipinski"]["passes"] and report["lipinski"]["values"].get("MW", 0) > 100

    def feedback(self, report: Dict[str, Any]) -> str:
        if not report["valid"]:
            return "❌ Invalid SMILES — could not parse molecule. Try a different structure."
        lip = report["lipinski"]
        lines = ["Lipinski Rule-of-Five check:"]
        for rule, passed in lip["rules"].items():
            icon = "✅" if passed else "❌"
            lines.append(f"  {icon} {rule}")
        vals = lip["values"]
        lines.append(
            f"Properties: MW={vals.get('MW','?')}, LogP={vals.get('LogP','?')}, "
            f"HBD={vals.get('HBD','?')}, HBA={vals.get('HBA','?')}"
        )
        violations = lip["violations"]
        if violations == 0:
            lines.append("🎉 All rules pass! Drug-like molecule.")
        else:
            lines.append(f"⚠️ {violations} violation(s). Modify the molecule to fix them.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Task 2: QED Optimization (Medium)
# ---------------------------------------------------------------------------

class QEDOptimizationTask(Task):
    name = "qed-optimization"
    description = (
        "Maximize the QED (Quantitative Estimate of Drug-likeness) score of proposed molecules. "
        "Target QED ≥ 0.6. Scores proportional to QED achieved."
    )
    max_steps = 15
    system_prompt = """You are an expert computational chemist optimizing molecules for drug-likeness.

TASK: Propose molecules with high QED (Quantitative Estimate of Drug-likeness) scores.
Target: QED ≥ 0.6 (range 0–1, higher is better).

QED combines: molecular weight, logP, HBA, HBD, PSA, rotatable bonds, aromaticity, and alerts.

RESPONSE FORMAT: Always include:
  [SMILES: <your_smiles_here>]

STRATEGY:
- Start with known drug scaffolds (benzene rings, heterocycles)
- Balance lipophilicity: add 1–2 polar groups (-OH, -NH2, -C(=O)O)
- Avoid excessive MW (250–400 Da is sweet spot)
- Avoid too many rotatable bonds (keep ≤ 8)
- Avoid structural alerts (reactive groups like Michael acceptors, epoxides)

EXAMPLES of high-QED molecules:
- Aspirin: CC(=O)Oc1ccccc1C(=O)O  (QED ~0.55)
- Caffeine: CN1C=NC2=C1C(=O)N(C(=O)N2C)C  (QED ~0.56)
- Ibuprofen: CC(C)Cc1ccc(cc1)C(C)C(=O)O  (QED ~0.73)

The environment will score each molecule and give you feedback. Iterate and improve!
"""

    def grade(self, report: Dict[str, Any], step: int, history: List[Dict]) -> float:
        if not report["valid"]:
            return 0.0
        qed = report["qed"]
        # Linear score up to 0.6, then bonus
        if qed >= 0.6:
            score = 0.8 + (qed - 0.6) * 0.5  # 0.8 to 1.0 for QED 0.6–1.0
        else:
            score = qed / 0.6 * 0.8  # 0.0 to 0.8 linearly
        return round(min(score, 1.0), 4)

    def is_done(self, report: Dict[str, Any], step: int, cumulative_reward: float) -> bool:
        return report["valid"] and report["qed"] >= 0.75

    def feedback(self, report: Dict[str, Any]) -> str:
        if not report["valid"]:
            return "❌ Invalid SMILES. Propose a valid molecule."
        qed = report["qed"]
        bar_len = int(qed * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        status = "🎯 Target reached!" if qed >= 0.6 else ("📈 Getting there!" if qed >= 0.4 else "📉 Keep improving")
        return (
            f"QED Score: {qed:.4f}\n"
            f"Progress: [{bar}] {qed*100:.1f}%\n"
            f"Target: QED ≥ 0.60 {status}\n"
            f"SA Score: {report['sa_score']:.2f} (synthesizability; lower=better)\n"
            f"Lipinski violations: {report['lipinski']['violations']}"
        )


# ---------------------------------------------------------------------------
# Task 3: Multi-Objective (Hard)
# ---------------------------------------------------------------------------

class MultiObjectiveTask(Task):
    name = "multi-objective"
    description = (
        "Multi-objective drug discovery: maximize QED, minimize SA score (≤4), "
        "pass all Lipinski rules, and maintain novelty vs a reference drug set."
    )
    max_steps = 20
    system_prompt = """You are a world-class drug discovery scientist optimizing molecules across multiple objectives simultaneously.

TASK: Design a novel, synthesizable, drug-like molecule optimized across 4 objectives:

1. QED (Drug-likeness): Maximize — target ≥ 0.6
2. SA Score (Synthesizability): Minimize — target ≤ 4.0 (1=easy, 10=hard)
3. Lipinski Rule-of-Five: All 4 rules must pass (MW≤500, LogP≤5, HBD≤5, HBA≤10)
4. Novelty: Must be chemically distinct from known reference drugs

SCORING (equal weights, each 0–0.25):
  score = 0.25*qed_component + 0.25*sa_component + 0.25*lipinski_component + 0.25*novelty

RESPONSE FORMAT:
  [SMILES: <your_smiles_here>]
  Rationale: <brief explanation of your design choices>

STRATEGY:
- Consider privileged drug scaffolds: indoles, benzimidazoles, quinolines, piperidines
- Introduce diversity: modify known drugs with bioisosteres
- Balance all properties — a perfect QED but poor SA won't win
- Think about synthetic routes: avoid exotic functional groups

REFERENCE DRUGS TO BEAT (propose something different):
- Aspirin: CC(=O)Oc1ccccc1C(=O)O
- Ibuprofen: CC(C)Cc1ccc(cc1)C(C)C(=O)O
- Caffeine: CN1C=NC2=C1C(=O)N(C(=O)N2C)C

This is the hardest task. Plan your molecule design carefully!
"""

    def grade(self, report: Dict[str, Any], step: int, history: List[Dict]) -> float:
        if not report["valid"]:
            return 0.0

        # Component 1: QED (target ≥ 0.6)
        qed = report["qed"]
        qed_score = min(qed / 0.6, 1.0) * 0.25

        # Component 2: SA score (target ≤ 4.0)
        sa = report["sa_score"]
        sa_score = max(0.0, (10.0 - sa) / 6.0) * 0.25  # 10→0=0, 4→1=0.25

        # Component 3: Lipinski (all 4 rules)
        lip = report["lipinski"]
        rules_passed = sum(1 for v in lip["rules"].values() if v)
        lip_score = (rules_passed / 4.0) * 0.25

        # Component 4: Novelty (vs reference set)
        novelty = report.get("novelty", 1.0)
        novelty_score = novelty * 0.25

        total = qed_score + sa_score + lip_score + novelty_score
        return round(min(total, 1.0), 4)

    def is_done(self, report: Dict[str, Any], step: int, cumulative_reward: float) -> bool:
        if not report["valid"]:
            return False
        return (
            report["qed"] >= 0.6
            and report["sa_score"] <= 4.0
            and report["lipinski"]["passes"]
            and report.get("novelty", 0) >= 0.4
        )

    def feedback(self, report: Dict[str, Any]) -> str:
        if not report["valid"]:
            return "❌ Invalid SMILES. Try a different structure."

        qed = report["qed"]
        sa = report["sa_score"]
        lip = report["lipinski"]
        novelty = report.get("novelty", 1.0)

        def fmt(val, target, hi_good=True):
            ok = (val >= target) if hi_good else (val <= target)
            return ("✅" if ok else "❌") + f" {val:.3f} (target: {'≥' if hi_good else '≤'}{target})"

        lip_status = "✅ All pass" if lip["passes"] else f"❌ {lip['violations']} violation(s)"
        return (
            f"Multi-objective scores:\n"
            f"  QED:      {fmt(qed, 0.6, hi_good=True)}\n"
            f"  SA Score: {fmt(sa, 4.0, hi_good=False)}\n"
            f"  Lipinski: {lip_status}\n"
            f"  Novelty:  {fmt(novelty, 0.4, hi_good=True)}\n"
            f"  Combined: {self.grade(report, step, []):.4f} / 1.0"
        )


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASKS: Dict[str, Task] = {
    "lipinski-filter": LipinskiFilterTask(
        name="lipinski-filter",
        description=LipinskiFilterTask.description,
        max_steps=10,
        system_prompt=LipinskiFilterTask.system_prompt,
    ),
    "qed-optimization": QEDOptimizationTask(
        name="qed-optimization",
        description=QEDOptimizationTask.description,
        max_steps=15,
        system_prompt=QEDOptimizationTask.system_prompt,
    ),
    "multi-objective": MultiObjectiveTask(
        name="multi-objective",
        description=MultiObjectiveTask.description,
        max_steps=20,
        system_prompt=MultiObjectiveTask.system_prompt,
    ),
}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"Unknown task '{name}'. Valid tasks: {list(TASKS.keys())}")
    return TASKS[name]