"""
molecule_utils.py
=================
Utility functions for molecular property calculation using RDKit.
All functions are stateless and CPU-only — no GPU or external APIs needed.
"""

from __future__ import annotations
import re
from typing import Optional, Tuple, Dict, Any

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED, AllChem, RDConfig
    from rdkit.Chem.rdMolDescriptors import CalcTPSA
    import os
    import sys
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    SA_AVAILABLE = True
except ImportError:
    SA_AVAILABLE = False

# Fallback SA scorer if sascorer not accessible
def _sa_fallback(mol) -> float:
    """Lightweight SA approximation based on ring complexity and MW."""
    try:
        from rdkit.Chem import rdMolDescriptors
        mw = Descriptors.MolWt(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        rotatable = rdMolDescriptors.CalcNumRotatableBonds(mol)
        # Heuristic: bigger, more rigid, more rings = harder to synthesize
        score = 1.0 + (mw / 500.0) + (rings * 0.5) + (rotatable * 0.05)
        return min(score, 10.0)
    except Exception:
        return 5.0  # neutral default


def smiles_to_mol(smiles: str) -> Optional[Any]:
    """Parse SMILES to RDKit Mol object. Returns None if invalid."""
    if not smiles or not isinstance(smiles, str):
        return None
    smiles = smiles.strip()
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol  # None if invalid
    except Exception:
        return None


def extract_smiles(text: str) -> Optional[str]:
    """
    Extract SMILES string from agent free-form text.
    Priority order:
    1. [SMILES: ...] notation
    2. SMILES: ... notation
    3. First valid SMILES-looking token
    """
    if not text:
        return None

    # Pattern 1: [SMILES: CCO]
    m = re.search(r'\[SMILES:\s*([^\]]+)\]', text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        if smiles_to_mol(candidate):
            return candidate

    # Pattern 2: SMILES: CCO
    m = re.search(r'SMILES:\s*(\S+)', text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().rstrip('.,;')
        if smiles_to_mol(candidate):
            return candidate

    # Pattern 3: scan tokens for valid SMILES
    tokens = text.split()
    for token in tokens:
        token = token.strip('[]().,;\'"`')
        if len(token) > 2 and smiles_to_mol(token):
            return token

    return None


def calculate_qed(mol) -> float:
    """Calculate QED (Quantitative Estimate of Drug-likeness). Range [0, 1]."""
    try:
        return float(QED.qed(mol))
    except Exception:
        return 0.0


def calculate_sa_score(mol) -> float:
    """
    Calculate Synthetic Accessibility score. Range [1, 10].
    1 = very easy to synthesize, 10 = very hard.
    """
    try:
        if SA_AVAILABLE:
            return float(sascorer.calculateScore(mol))
        else:
            return _sa_fallback(mol)
    except Exception:
        return _sa_fallback(mol)


def check_lipinski(mol) -> Dict[str, Any]:
    """
    Check Lipinski Rule of Five.
    Returns dict with per-rule results and violation count.
    """
    try:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        tpsa = CalcTPSA(mol)

        rules = {
            "MW <= 500": mw <= 500,
            "LogP <= 5": logp <= 5,
            "HBD <= 5": hbd <= 5,
            "HBA <= 10": hba <= 10,
        }
        violations = sum(1 for v in rules.values() if not v)

        return {
            "violations": violations,
            "passes": violations == 0,
            "rules": rules,
            "values": {
                "MW": round(mw, 2),
                "LogP": round(logp, 2),
                "HBD": hbd,
                "HBA": hba,
                "TPSA": round(tpsa, 2),
            }
        }
    except Exception:
        return {
            "violations": 4,
            "passes": False,
            "rules": {},
            "values": {}
        }


def calculate_novelty(smiles: str, reference_smiles: list) -> float:
    """
    Calculate novelty score: 1.0 if the molecule is not in the reference set,
    0.0 if it is an exact match, graded by Tanimoto similarity otherwise.
    """
    try:
        mol = smiles_to_mol(smiles)
        if mol is None:
            return 0.0
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

        max_sim = 0.0
        for ref_smi in reference_smiles:
            ref_mol = smiles_to_mol(ref_smi)
            if ref_mol is None:
                continue
            ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
            from rdkit import DataStructs
            sim = DataStructs.TanimotoSimilarity(fp, ref_fp)
            max_sim = max(max_sim, sim)

        # Novelty = 1 - max_similarity (novel = dissimilar)
        return round(1.0 - max_sim, 4)
    except Exception:
        return 0.5  # neutral if calculation fails


def full_molecule_report(smiles: str, reference_smiles: list = None) -> Dict[str, Any]:
    """
    Compute all properties for a SMILES string.
    Returns a comprehensive dict of all relevant drug discovery metrics.
    """
    report = {
        "smiles": smiles,
        "valid": False,
        "qed": 0.0,
        "sa_score": 10.0,
        "lipinski": {"violations": 4, "passes": False, "rules": {}, "values": {}},
        "novelty": 0.0,
        "canonical_smiles": None,
    }

    mol = smiles_to_mol(smiles)
    if mol is None:
        return report

    report["valid"] = True
    report["canonical_smiles"] = Chem.MolToSmiles(mol)
    report["qed"] = calculate_qed(mol)
    report["sa_score"] = calculate_sa_score(mol)
    report["lipinski"] = check_lipinski(mol)
    if reference_smiles:
        report["novelty"] = calculate_novelty(smiles, reference_smiles)
    else:
        report["novelty"] = 1.0  # assume novel if no reference

    return report