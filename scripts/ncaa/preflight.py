#!/usr/bin/env python3
"""
Residue-agnostic preflight validator and 3D geometry/chirality checker for
non-canonical amino acids (ncAAs).

Shared by:
  * scripts/ncaa/ncaa_pipeline.py (CLI / automated pipeline gate)
  * app.py (Streamlit interactive SMILES preflight & readiness tester)
  * tests/test_ncaa_pipeline.py (regression suite)

Design invariants:
  * Depends only on Python stdlib + RDKit (runs cleanly on Streamlit Cloud).
  * Zero residue-name hardcoding and zero canonical-parent assumptions.
  * Classifies backbone scaffolds explicitly so unsupported classes fail fast
    with actionable diagnostics instead of silently corrupting outputs.
  * Evaluates L/D alpha-carbon 3D chirality via the geometric CORN rule /
    signed volume det(v_N, v_C, v_R), which is independent of CIP priority
    exceptions (Cys, SeCys, halo-Ala, etc.).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

# Canonical L-AAs, common protonation states, caps, solvent/ions, and Rosetta
# reserved 3-letter names that must not be shadowed by a custom ncAA.
RESERVED_RESIDUE_NAMES = frozenset({
    # 20 canonical L-AAs
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    # Common protonation / tautomer / disulfide variants
    "ASH", "CYM", "CYX", "GLH", "HID", "HIE", "HIP", "LYN", "MSE", "SEC", "PYL",
    # Caps, termini, water, ions, generic placeholders
    "ACE", "NME", "NHE", "NH2", "FOR", "HOH", "WAT", "TIP", "SOL",
    "NA", "CL", "K", "MG", "CA", "ZN", "FE", "MN", "CU", "UNK", "XAA", "LIG",
})

# Elements supported by psi4_esp.py VDW table (Bondi radii).
ESP_VDW_ELEMENTS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg",
    "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "I",
})

# Elements routinely typed cleanly by Rosetta molfile_to_params_polymer.py
# and AmberTools GAFF2/ff14SB.
STANDARD_ORGANIC_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"})
ROSETTA_UNSUPPORTED_ELEMENTS = frozenset({"Se", "Te", "As", "Sn", "Hg", "Pb", "Pt", "Au", "Pd", "Ru", "Rh"})

VALID_PROTECTING_GROUPS = (
    "boc", "fmoc", "cbz", "ace", "tf", "bn", "me_ester", "et_ester", "tbdms", "phth"
)

# Scaffold SMARTS ordered from most specific to most general.
# Note: [!#1:3] excludes hydrogens from matching the sidechain attachment.
_SMARTS_CACHE: dict[str, Chem.Mol] = {}


def _smarts(pattern: str) -> Chem.Mol:
    mol = _SMARTS_CACHE.get(pattern)
    if mol is None:
        mol = Chem.MolFromSmarts(pattern)
        if mol is None:
            raise ValueError(f"Invalid SMARTS pattern: {pattern}")
        _SMARTS_CACHE[pattern] = mol
    return mol


# Backbone patterns (operated on heavy-atom / implicit-H RDKit graph).
PAT_CAPPED_DIPEPTIDE = (
    "[CH3][CX3](=[OX1])[NX3H1][CX4H1]([!#1])[CX3](=[OX1])[NX3H1][CH3]"
)
PAT_ZWITTERION_ALPHA = "[NX4H3+][CX4H1]([!#1])[CX3](=[OX1])[OX1-]"
PAT_CYCLIC_SEC_AMINE = "[NX3H1;R:1][CX4H1;R:2][CX3:3](=[OX1:4])[OX2H1,NX3H2:5]"
PAT_ALPHA_ALPHA_DISUB = "[NX3H2,NX3H1:1][CX4H0:2]([!#1])([!#1])[CX3:3](=[OX1:4])[OX2H1,NX3H2:5]"
PAT_N_METHYL_ALPHA = "[NX3H1;!R:1]([CX4H3])[CX4H1:2]([!#1:3])[CX3:4](=[OX1:5])[OX2H1,NX3H2:6]"
PAT_GLYCINE = "[NX3H2,NX3H1;!R:1][CX4H2:2][CX3:3](=[OX1:4])[OX2H1,NX3H2:5]"
# Primary or N-protected alpha-amino acid (free COOH or ester/amide C-term).
PAT_FREE_ALPHA_AA = "[NX3H2,NX3H1;!R:1][CX4H1:2]([!#1:3])[CX3:4](=[OX1:5])[OX2H1,OX2H0,NX3H2:6]"
PAT_BETA_AA = "[NX3H2,NX3H1][CX4][CX4][CX3](=[OX1])[OX2H1]"
PAT_GAMMA_AA = "[NX3H2,NX3H1][CX4][CX4][CX4][CX3](=[OX1])[OX2H1]"
PAT_PEPTOID = "[NX3;H0,H1;!R]([!#1])[CX4H2][CX3](=[OX1])[OX2H1]"


# ---------------------------------------------------------------------------
# 3D Geometry & Chirality Utilities (reused by pipeline, validate, tests)
# ---------------------------------------------------------------------------

def _sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(v, v))


def bond_angle_deg(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    """Return angle A-B-C in degrees."""
    u = _sub(a, b)
    v = _sub(c, b)
    du = _norm(u)
    dv = _norm(v)
    if du < 1e-8 or dv < 1e-8:
        raise ValueError("Degenerate zero-length bond while computing angle")
    cos_t = max(-1.0, min(1.0, _dot(u, v) / (du * dv)))
    return math.degrees(math.acos(cos_t))


def classify_3d_alpha_chirality(
    pos_n: tuple[float, float, float],
    pos_ca: tuple[float, float, float],
    pos_c: tuple[float, float, float],
    pos_r: tuple[float, float, float],
    pos_ha: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Determine geometric L/D chirality at CA directly from 3D coordinates.

    Uses the Fischer / CORN rule: looking down the HA -> CA vector, the
    substituents CO (C) -> R (first sidechain heavy atom) -> N go clockwise
    for an L-amino acid and counter-clockwise for a D-amino acid.

    Equivalently, the signed volume det(v_N, v_C, v_R) = v_N . (v_C x v_R)
    is strictly positive for L-AAs and strictly negative for D-AAs, completely
    independent of CIP atomic-number priority (works identically for Cys,
    SeCys, fluoromethylalanine, etc.).
    """
    v_n = _sub(pos_n, pos_ca)
    v_c = _sub(pos_c, pos_ca)
    v_r = _sub(pos_r, pos_ca)
    det_val = _dot(v_n, _cross(v_c, v_r))

    corn_signs = None
    if pos_ha is not None:
        g = _sub(pos_ca, pos_ha)  # gaze direction: HA -> CA
        corn_signs = {
            "C_to_R": round(_dot(_cross(v_c, v_r), g), 4),
            "R_to_N": round(_dot(_cross(v_r, v_n), g), 4),
            "N_to_C": round(_dot(_cross(v_n, v_c), g), 4),
        }

    if abs(det_val) < 0.25:
        chirality = "PLANAR_OR_DISTORTED"
    elif det_val > 0:
        chirality = "L"
    else:
        chirality = "D"

    return {
        "chirality": chirality,
        "signed_volume": round(det_val, 4),
        "corn": corn_signs,
    }


def check_sdf_backbone_geometry(
    sdf_path: Path | str,
    expected_chirality: str | None = None,
    n_ca_c_bounds: tuple[float, float] = (105.0, 118.0),
) -> dict[str, Any]:
    """Audit 3D backbone bond lengths, N-CA-C angle, and L/D chirality of a prototype SDF."""
    sdf_path = Path(sdf_path)
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Could not load 3D conformer from {sdf_path}")

    text = sdf_path.read_text(errors="replace")
    m_names = re.search(r">\s*<PDBAtomNames>[^\n]*\n([^\n]+)", text)
    if not m_names:
        raise ValueError(f"{sdf_path}: missing <PDBAtomNames> property")
    names = [n.strip() for n in m_names.group(1).split(",")]
    name_to_idx = {name: i for i, name in enumerate(names)}

    conf = mol.GetConformer()

    def xyz(idx: int) -> tuple[float, float, float]:
        p = conf.GetAtomPosition(idx)
        return (float(p.x), float(p.y), float(p.z))

    missing = [k for k in ("N", "CA", "C", "O") if k not in name_to_idx]
    if missing:
        raise ValueError(f"{sdf_path}: missing backbone atoms in PDBAtomNames: {missing}")

    i_n, i_ca, i_c, i_o = (name_to_idx[k] for k in ("N", "CA", "C", "O"))
    p_n, p_ca, p_c, p_o = xyz(i_n), xyz(i_ca), xyz(i_c), xyz(i_o)

    # Identify first sidechain heavy atom attached to CA (not N, not C, not H).
    ca_atom = mol.GetAtomWithIdx(i_ca)
    r_candidates = [
        nbr.GetIdx() for nbr in ca_atom.GetNeighbors()
        if nbr.GetIdx() not in (i_n, i_c) and nbr.GetAtomicNum() > 1
    ]
    ha_candidates = [
        nbr.GetIdx() for nbr in ca_atom.GetNeighbors()
        if nbr.GetAtomicNum() == 1
    ]

    d_n_ca = _norm(_sub(p_n, p_ca))
    d_ca_c = _norm(_sub(p_ca, p_c))
    d_c_o = _norm(_sub(p_c, p_o))
    ang_n_ca_c = bond_angle_deg(p_n, p_ca, p_c)

    issues: list[str] = []
    if not (1.35 <= d_n_ca <= 1.56):
        issues.append(f"N-CA bond length out of range: {d_n_ca:.3f} A")
    if not (1.42 <= d_ca_c <= 1.62):
        issues.append(f"CA-C bond length out of range: {d_ca_c:.3f} A")
    if not (1.15 <= d_c_o <= 1.32):
        issues.append(f"C=O bond length out of range: {d_c_o:.3f} A")
    if not (n_ca_c_bounds[0] <= ang_n_ca_c <= n_ca_c_bounds[1]):
        issues.append(
            f"N-CA-C angle distorted: {ang_n_ca_c:.2f} deg "
            f"(expected {n_ca_c_bounds[0]:.0f}-{n_ca_c_bounds[1]:.0f} deg)"
        )

    chir_info = None
    if len(r_candidates) == 1:
        p_r = xyz(r_candidates[0])
        p_ha = xyz(ha_candidates[0]) if ha_candidates else None
        chir_info = classify_3d_alpha_chirality(p_n, p_ca, p_c, p_r, p_ha)
        if expected_chirality in ("L", "D") and chir_info["chirality"] != expected_chirality:
            issues.append(
                f"3D chirality mismatch: expected {expected_chirality}, "
                f"measured {chir_info['chirality']} "
                f"(signed_volume={chir_info['signed_volume']})"
            )

    return {
        "ok": len(issues) == 0,
        "bond_N_CA": round(d_n_ca, 4),
        "bond_CA_C": round(d_ca_c, 4),
        "bond_C_O": round(d_c_o, 4),
        "angle_N_CA_C": round(ang_n_ca_c, 2),
        "chirality_3d": chir_info,
        "issues": issues,
    }


def check_params_backbone_icoor(
    params_path: Path | str,
    expected_chirality: str | None = None,
    n_ca_c_bounds: tuple[float, float] = (105.0, 118.0),
) -> dict[str, Any]:
    """Inspect Rosetta .params ICOOR_INTERNAL for N-CA-C angle and CB chirality sign."""
    text = Path(params_path).read_text(errors="replace")
    n_ca_c_deg = None
    cb_torsion = None
    issues: list[str] = []

    for line in text.splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "ICOOR_INTERNAL":
            atom, phi, theta, _d, parent, angle_ref, tors_ref = (
                p[1], float(p[2]), float(p[3]), float(p[4]), p[5], p[6], p[7]
            )
            if atom == "C" and parent == "CA" and angle_ref == "N":
                # Rosetta ICOOR theta is the external angle (180 - internal bond angle).
                n_ca_c_deg = round(180.0 - theta, 2)
            elif atom == "CB" and parent == "CA" and angle_ref == "N" and tors_ref == "C":
                cb_torsion = round(phi, 2)

    if n_ca_c_deg is not None and not (n_ca_c_bounds[0] <= n_ca_c_deg <= n_ca_c_bounds[1]):
        issues.append(
            f"params ICOOR N-CA-C angle distorted: {n_ca_c_deg:.2f} deg "
            f"(expected {n_ca_c_bounds[0]:.0f}-{n_ca_c_bounds[1]:.0f} deg)"
        )

    icoor_chirality = None
    if cb_torsion is not None:
        # Standard Rosetta ICOOR_INTERNAL CB ... CA N C: ~ -122 deg for L-AA, +122 deg for D-AA.
        if -160.0 <= cb_torsion <= -80.0:
            icoor_chirality = "L"
        elif 80.0 <= cb_torsion <= 160.0:
            icoor_chirality = "D"
        else:
            icoor_chirality = "UNUSUAL"
        if expected_chirality in ("L", "D") and icoor_chirality != expected_chirality:
            issues.append(
                f"params ICOOR CB torsion ({cb_torsion:+.2f} deg) indicates {icoor_chirality}, "
                f"expected {expected_chirality}"
            )

    return {
        "ok": len(issues) == 0,
        "icoor_angle_N_CA_C": n_ca_c_deg,
        "icoor_cb_torsion": cb_torsion,
        "icoor_chirality": icoor_chirality,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Input Loading & Normalization
# ---------------------------------------------------------------------------

def load_input_mol(raw_input: str) -> tuple[Chem.Mol, str]:
    """Load an RDKit Mol from a SMILES string or .smi/.smiles/.sdf file path."""
    raw = raw_input.strip()
    if not raw:
        raise ValueError("Empty input")
    src = Path(raw).expanduser()
    if src.exists() and src.is_file():
        suffix = src.suffix.lower()
        if suffix == ".sdf":
            suppl = Chem.SDMolSupplier(str(src), removeHs=False)
            mol = next((m for m in suppl if m is not None), None)
            if mol is None:
                raise ValueError(f"Could not parse SDF file: {src}")
            return mol, "sdf"
        if suffix in (".smi", ".smiles"):
            for line in src.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    smi = line.split()[0]
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        raise ValueError(f"Could not parse SMILES '{smi}' in {src}")
                    return mol, "smiles_file"
            raise ValueError(f"No SMILES found in {src}")
        raise ValueError(f"Unsupported input file suffix '{suffix}': {src}")

    if raw.startswith(("~", ".", "/")) or raw.lower().endswith((".smi", ".smiles", ".sdf")):
        raise FileNotFoundError(f"Input looks like a file path that does not exist: {src}")

    mol = Chem.MolFromSmiles(raw.split()[0])
    if mol is None:
        raise ValueError(f"Could not parse SMILES string: {raw}")
    return mol, "smiles"


def validate_residue_name(name: str | None) -> tuple[list[str], list[str]]:
    """Validate 3-character residue code for Rosetta/PDB/AMBER compatibility."""
    errors: list[str] = []
    warnings: list[str] = []
    if not name:
        errors.append("Residue --name is required (3 alphanumeric characters, e.g. 3YM or X01).")
        return errors, warnings
    if not re.fullmatch(r"[A-Z0-9]{3}", name):
        errors.append(
            f"Invalid residue name '{name}': must be exactly 3 uppercase ASCII "
            "alphanumeric characters ([A-Z0-9]{3})."
        )
    elif name.isdigit():
        errors.append(f"Invalid residue name '{name}': must contain at least one letter.")
    if name.upper() in RESERVED_RESIDUE_NAMES:
        errors.append(
            f"Residue name '{name}' collides with a canonical/reserved Rosetta or "
            "PDB residue name. Choose a unique 3-character code."
        )
    if name.startswith("D") and name[1:] in RESERVED_RESIDUE_NAMES:
        warnings.append(
            f"Residue name '{name}' starts with 'D' + canonical code; verify it "
            "does not collide with Rosetta built-in D-amino acids."
        )
    return errors, warnings


# ---------------------------------------------------------------------------
# Scaffold Classification & Chemical Feature Perception
# ---------------------------------------------------------------------------

def classify_backbone(mol_no_h: Chem.Mol) -> dict[str, Any]:
    """Classify the amino-acid backbone scaffold without residue hardcoding."""
    if mol_no_h.HasSubstructMatch(_smarts(PAT_CAPPED_DIPEPTIDE)):
        return {
            "scaffold_class": "CAPPED_DIPEPTIDE",
            "supported_now": False,
            "reason": (
                "Input already appears to carry Ace/NMe caps. Pass a free or "
                "protected amino acid instead, or pass --remove-existing-caps "
                "only if genuine terminal ACE/NME caps must be stripped."
            ),
            "matches": [],
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_ZWITTERION_ALPHA)):
        return {
            "scaffold_class": "ZWITTERION_ALPHA_AA",
            "supported_now": False,
            "reason": (
                "Input is zwitterionic ([NH3+]...C(=O)[O-]). Neutralize the "
                "alpha-amino and alpha-carboxyl termini (N...C(=O)O) before "
                "capping, while keeping intended sidechain charges intact."
            ),
            "matches": list(mol_no_h.GetSubstructMatches(_smarts(PAT_ZWITTERION_ALPHA))),
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_CYCLIC_SEC_AMINE)):
        return {
            "scaffold_class": "CYCLIC_SECONDARY_AMINE",
            "supported_now": False,
            "reason": (
                "Proline-like cyclic secondary amine backbone detected (Class 2). "
                "Current primary-amide prototype/Rosetta path fails on cyclic N; "
                "requires a dedicated Class 2 cyclic-N handler."
            ),
            "matches": list(mol_no_h.GetSubstructMatches(_smarts(PAT_CYCLIC_SEC_AMINE))),
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_ALPHA_ALPHA_DISUB)):
        return {
            "scaffold_class": "ALPHA_ALPHA_DISUBSTITUTED",
            "supported_now": False,
            "reason": (
                "Alpha,alpha-disubstituted amino acid detected (no CA-HA, e.g. Aib; "
                "Class 2). Requires a dedicated Class 2 handler."
            ),
            "matches": list(mol_no_h.GetSubstructMatches(_smarts(PAT_ALPHA_ALPHA_DISUB))),
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_N_METHYL_ALPHA)):
        return {
            "scaffold_class": "N_METHYL_ALPHA_AA",
            "supported_now": False,
            "reason": (
                "N-methylated alpha-amino acid detected (Class 2). Requires a "
                "dedicated N-methylation handler (current prototype/Rosetta "
                "polymer path crashes without N-H)."
            ),
            "matches": list(mol_no_h.GetSubstructMatches(_smarts(PAT_N_METHYL_ALPHA))),
        }

    alpha_matches = list(mol_no_h.GetSubstructMatches(_smarts(PAT_FREE_ALPHA_AA)))
    if alpha_matches:
        return {
            "scaffold_class": "ALPHA_AA",
            "supported_now": True,
            "reason": "Canonical L/D alpha-amino acid scaffold (Class 1).",
            "matches": alpha_matches,
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_GLYCINE)):
        return {
            "scaffold_class": "GLYCINE_BACKBONE",
            "supported_now": False,
            "reason": "Glycine-like backbone with no non-H sidechain.",
            "matches": [],
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_PEPTOID)):
        return {
            "scaffold_class": "PEPTOID",
            "supported_now": False,
            "reason": "Peptoid (N-substituted glycine) detected (Class 3; not yet supported).",
            "matches": [],
        }

    # Check for general non-α backbone polymer linkers (β/γ/ω-AAs, CuAAC click-triazole linkers,
    # peptidomimetic scaffolds with free -NH2/-NHR and -COOH separated by >= 3 bonds).
    try:
        import non_alpha_linker_builder as nalb
        term = nalb.detect_non_alpha_linker_termini(mol_no_h)
    except Exception:
        term = None
    if term is not None:
        return {
            "scaffold_class": "NON_ALPHA_LINKER",
            "supported_now": True,
            "reason": (
                f"Non-alpha backbone polymer linker (path length {term['path_len']} bonds between N and C; "
                "supported via ACE/NME capping + Psi4 QM/PyRESP + Rosetta TYPE POLYMER .params)."
            ),
            "matches": [],
            "linker_termini": term,
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_BETA_AA)):
        return {
            "scaffold_class": "BETA_AA",
            "supported_now": False,
            "reason": "Beta-amino acid detected (Class 3; not yet supported).",
            "matches": [],
        }

    if mol_no_h.HasSubstructMatch(_smarts(PAT_GAMMA_AA)):
        return {
            "scaffold_class": "GAMMA_AA",
            "supported_now": False,
            "reason": "Gamma-amino acid detected (Class 3; not yet supported).",
            "matches": [],
        }

    return {
        "scaffold_class": "UNKNOWN",
        "supported_now": False,
        "reason": (
            "No recognized amino-acid backbone found. Verify SMILES or specify "
            "applicable --protecting-groups."
        ),
        "matches": [],
    }


def _extract_sidechain_atom_indices(mol_no_h: Chem.Mol, match: tuple[int, ...]) -> set[int]:
    """Graph-walk from the sidechain attachment atom without crossing back through CA."""
    n_idx, ca_idx, r_idx, c_idx = match[0], match[1], match[2], match[3]
    blocked = {n_idx, ca_idx, c_idx}
    visited = {r_idx}
    stack = [r_idx]
    while stack:
        cur = stack.pop()
        for nbr in mol_no_h.GetAtomWithIdx(cur).GetNeighbors():
            ni = nbr.GetIdx()
            if ni not in blocked and ni not in visited:
                visited.add(ni)
                stack.append(ni)
    return visited


def analyze_sidechain_chemistry(
    mol_no_h: Chem.Mol,
    match: tuple[int, ...] | None,
    formal_charge: int,
    chirality: str,
) -> dict[str, Any]:
    """Predict Rosetta PROPERTIES, ring/pucker/rotamer strategy, and chemistry flags."""
    props = ["PROTEIN", "POLYMER", "ALPHA_AA"]
    if chirality == "L":
        props.append("L_AA")
    elif chirality == "D":
        props.append("D_AA")

    if formal_charge != 0:
        props.append("CHARGED")

    if match is None:
        return {
            "predicted_properties": props,
            "has_aromatic_ring": False,
            "has_saturated_ring": False,
            "sidechain_heavy_atoms": 0,
            "sidechain_rotatable_bonds": 0,
            "extra_chiral_centers": 0,
            "has_ether_oxygen": False,
            "has_sidechain_amide": False,
            "rotamer_recommendation": "manual_review",
        }

    sc_indices = _extract_sidechain_atom_indices(mol_no_h, match)
    ca_idx = match[1]
    ri = mol_no_h.GetRingInfo()

    sc_aromatic_atoms = [i for i in sc_indices if mol_no_h.GetAtomWithIdx(i).GetIsAromatic()]
    sc_rings = [r for r in ri.AtomRings() if any(i in sc_indices for i in r)]
    has_aromatic_ring = len(sc_aromatic_atoms) > 0
    has_saturated_ring = any(
        not all(mol_no_h.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        for ring in sc_rings
    )

    # Check polar / H-bond / thiol / ether / sidechain-amide motifs.
    sc_elements = {mol_no_h.GetAtomWithIdx(i).GetSymbol() for i in sc_indices}
    has_polar_hetero = bool(sc_elements & {"N", "O", "S", "P"})
    has_thiol = any(
        mol_no_h.GetAtomWithIdx(i).GetSymbol() == "S"
        and mol_no_h.GetAtomWithIdx(i).GetTotalNumHs() > 0
        for i in sc_indices
    )
    has_ether_oxygen = any(
        mol_no_h.GetAtomWithIdx(i).GetSymbol() == "O"
        and mol_no_h.GetAtomWithIdx(i).GetDegree() == 2
        and all(
            nbr.GetAtomicNum() == 6
            and not any(
                b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nbr).GetAtomicNum() == 8
                for b in nbr.GetBonds()
            )
            for nbr in mol_no_h.GetAtomWithIdx(i).GetNeighbors()
        )
        for i in sc_indices
    )
    has_sidechain_amide = any(
        all(idx in sc_indices for idx in m)
        for m in mol_no_h.GetSubstructMatches(_smarts("[CX3](=[OX1])[NX3H1][CX4H3]"))
    )

    if has_aromatic_ring:
        props.append("AROMATIC")
    elif not sc_rings:
        props.append("ALIPHATIC")

    if has_polar_hetero and formal_charge == 0:
        props.append("POLAR")
    if has_thiol:
        props.append("SIDECHAIN_THIOL")

    # Estimate rotatable sidechain single bonds (excluding rings, terminal atoms, amides).
    rot_bonds = 0
    for bond in mol_no_h.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if not ((u in sc_indices and v in sc_indices) or (u == ca_idx and v in sc_indices) or (v == ca_idx and u in sc_indices)):
            continue
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        au, av = mol_no_h.GetAtomWithIdx(u), mol_no_h.GetAtomWithIdx(v)
        if au.GetDegree() <= 1 or av.GetDegree() <= 1:
            continue
        rot_bonds += 1

    # Count stereocenters outside CA.
    chiral_centers = Chem.FindMolChiralCenters(
        mol_no_h, includeUnassigned=True, useLegacyImplementation=False
    )
    extra_chiral = [idx for idx, _ in chiral_centers if idx != ca_idx]

    if has_saturated_ring:
        rotamer_rec = "PDB_ROTAMERS (saturated ring puckers cannot be sampled by CHI alone)"
    elif rot_bonds >= 3 or len(sc_indices) >= 12 or has_aromatic_ring:
        rotamer_rec = "MakeRotLib (NCAA_ROTLIB_PATH) or verified chi-matched ROTAMER_AA"
    else:
        rotamer_rec = "MakeRotLib or verified chi-matched ROTAMER_AA"

    return {
        "predicted_properties": props,
        "has_aromatic_ring": has_aromatic_ring,
        "has_saturated_ring": has_saturated_ring,
        "sidechain_heavy_atoms": len(sc_indices),
        "sidechain_rotatable_bonds": rot_bonds,
        "extra_chiral_centers": len(extra_chiral),
        "has_ether_oxygen": has_ether_oxygen,
        "has_sidechain_amide": has_sidechain_amide,
        "rotamer_recommendation": rotamer_rec,
    }


def check_engine_compatibility(mol_with_h: Chem.Mol) -> dict[str, Any]:
    """Check empirical element and force-field compatibility across engines."""
    atoms = list(mol_with_h.GetAtoms())
    elements = sorted({a.GetSymbol() for a in atoms})
    max_z = max((a.GetAtomicNum() for a in atoms), default=1)

    mmff_ok = bool(AllChem.MMFFHasAllMoleculeParams(mol_with_h))
    missing_vdw = [el for el in elements if el not in ESP_VDW_ELEMENTS]
    rosetta_blocked = [el for el in elements if el in ROSETTA_UNSUPPORTED_ELEMENTS]
    non_standard = [el for el in elements if el not in STANDARD_ORGANIC_ELEMENTS]

    recommended_esp_basis = "6-31G*" if max_z <= 36 else "def2-SVP"
    recommended_opt_basis = "3-21G" if max_z <= 36 else "def2-SVP"
    recommended_mm_ff = "MMFF94s" if mmff_ok else "UFF"

    return {
        "elements": elements,
        "max_atomic_num": max_z,
        "rdkit_mmff94s": mmff_ok,
        "recommended_mm_ff": recommended_mm_ff,
        "psi4_6_31g_star_ok": max_z <= 36,
        "recommended_opt_basis": recommended_opt_basis,
        "recommended_esp_basis": recommended_esp_basis,
        "esp_vdw_missing": missing_vdw,
        "rosetta_unsupported_elements": rosetta_blocked,
        "non_standard_organic_elements": non_standard,
        "amber_gaff2_standard": len(non_standard) == 0,
    }


# ---------------------------------------------------------------------------
# Public Preflight Report API
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PreflightReport:
    ok: bool
    status: str  # "ready" | "ready_with_warnings" | "unsupported"
    name: str | None
    input_source: str
    canonical_smiles: str
    formula: str
    molecular_weight: float
    formal_charge: int
    expected_charge: int | None
    num_atoms_with_h: int
    scaffold: dict[str, Any]
    chemistry: dict[str, Any]
    engines: dict[str, Any]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def run_preflight(
    raw_input: str,
    name: str | None = None,
    charge: int | None = None,
    chirality: str = "L",
    protecting_groups: tuple[str, ...] | list[str] = (),
    remove_existing_caps: bool = False,
    opt_basis: str = "3-21G",
    esp_basis: str = "6-31G*",
    strict_name: bool = True,
) -> PreflightReport:
    """Run all residue-agnostic preflight checks on a SMILES or SDF input."""
    errors: list[str] = []
    warnings: list[str] = []

    if strict_name or name is not None:
        n_err, n_warn = validate_residue_name(name)
        errors.extend(n_err)
        warnings.extend(n_warn)

    mol_raw, input_source = load_input_mol(raw_input)

    # Reject multi-fragment salts/counterions immediately.
    frags = Chem.GetMolFrags(mol_raw)
    if len(frags) > 1:
        errors.append(
            f"Input contains {len(frags)} disconnected fragments (salts/counterions). "
            "Strip counterions and supply the single ncAA molecule."
        )

    mol_no_h = Chem.RemoveHs(mol_raw)
    Chem.AssignStereochemistry(mol_no_h, cleanIt=True, force=True)
    mol_with_h = Chem.AddHs(mol_no_h)

    formal_charge = int(Chem.GetFormalCharge(mol_no_h))
    canonical_smiles = Chem.MolToSmiles(mol_no_h, isomericSmiles=True, canonical=True)
    formula = rdMolDescriptors.CalcMolFormula(mol_no_h)
    mw = round(rdMolDescriptors.CalcExactMolWt(mol_no_h), 2)
    natoms_h = mol_with_h.GetNumAtoms()

    if charge is not None and charge != formal_charge:
        errors.append(
            f"Charge mismatch: --charge={charge:+d}, but RDKit formal charge of "
            f"input is {formal_charge:+d}. Set --charge {formal_charge} or fix "
            "the input protonation state."
        )

    # Check protecting-group arguments.
    pg_list = list(protecting_groups or ())
    unknown_pg = [g for g in pg_list if g not in VALID_PROTECTING_GROUPS]
    if unknown_pg:
        errors.append(f"Unknown protecting group(s): {', '.join(unknown_pg)}")

    # Scaffold classification.
    scaffold = classify_backbone(mol_no_h)
    if scaffold["scaffold_class"] == "CAPPED_DIPEPTIDE" and remove_existing_caps:
        scaffold["supported_now"] = True
        warnings.append(
            "Input appears pre-capped and --remove-existing-caps is enabled; "
            "verify that sidechain amides are not affected."
        )
    elif not scaffold["supported_now"]:
        if pg_list and scaffold["scaffold_class"] in ("UNKNOWN", "N_METHYL_ALPHA_AA"):
            warnings.append(
                f"Backbone class before deprotection is {scaffold['scaffold_class']}; "
                "re-verify backbone after removing protecting groups: "
                + ", ".join(pg_list)
            )
        else:
            errors.append(f"Unsupported backbone [{scaffold['scaffold_class']}]: {scaffold['reason']}")

    first_match = scaffold["matches"][0] if scaffold["matches"] else None
    if scaffold["scaffold_class"] == "ALPHA_AA" and len(scaffold["matches"]) > 1:
        warnings.append(
            f"Multiple ({len(scaffold['matches'])}) alpha-AA backbone matches found; "
            "confirm which alpha-center is the polymer backbone."
        )

    if scaffold["scaffold_class"] == "NON_ALPHA_LINKER":
        has_arom = any(a.GetIsAromatic() for a in mol_no_h.GetAtoms())
        ri = mol_no_h.GetRingInfo()
        has_sat = any(not all(mol_no_h.GetAtomWithIdx(i).GetIsAromatic() for i in r) for r in ri.AtomRings())
        props_l = ["POLYMER"]
        if has_arom:
            props_l.append("AROMATIC")
        if formal_charge != 0:
            props_l.append("CHARGED")
        chemistry = {
            "predicted_properties": props_l,
            "has_aromatic_ring": has_arom,
            "has_saturated_ring": has_sat,
            "sidechain_heavy_atoms": mol_no_h.GetNumAtoms(),
            "sidechain_rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol_no_h)),
            "extra_chiral_centers": len(Chem.FindMolChiralCenters(mol_no_h, includeUnassigned=True, useLegacyImplementation=False)),
            "has_ether_oxygen": False,
            "has_sidechain_amide": False,
            "rotamer_recommendation": "Non-α polymer backbone linker (ACE/NME capped QM+RESP + TYPE POLYMER .params)",
        }
    else:
        chemistry = analyze_sidechain_chemistry(mol_no_h, first_match, formal_charge, chirality)
    engines = check_engine_compatibility(mol_with_h)

    if engines["rosetta_unsupported_elements"]:
        errors.append(
            "Unsupported element(s) for Rosetta molfile_to_params_polymer.py: "
            + ", ".join(engines["rosetta_unsupported_elements"])
        )
    if engines["esp_vdw_missing"]:
        errors.append(
            "Element(s) missing from psi4_esp.py Bondi VDW table: "
            + ", ".join(engines["esp_vdw_missing"])
        )
    if not engines["rdkit_mmff94s"]:
        warnings.append(
            "MMFF94s parameters are unavailable for this molecule "
            f"(elements: {', '.join(engines['elements'])}); UFF fallback will be needed."
        )
    if not engines["psi4_6_31g_star_ok"] and "6-31G" in esp_basis.upper():
        warnings.append(
            f"Element with Z={engines['max_atomic_num']} > 36 is unsupported by "
            f"Psi4 {esp_basis}; pipeline will auto-switch to {engines['recommended_esp_basis']}."
        )
    if chemistry["has_sidechain_amide"]:
        warnings.append(
            "Sidechain contains an N-methylamide motif; ensure default "
            "protecting-group removal is disabled so it is not cleaved."
        )
    if chemistry["has_ether_oxygen"]:
        warnings.append(
            "Sidechain contains an ether oxygen; verify Rosetta atom typing "
            "(Oet3 vs OH) in the chemistry audit stage."
        )
    if chemistry["has_saturated_ring"]:
        warnings.append(
            "Sidechain contains a saturated ring; torsion-space CHI angles cannot "
            "sample ring puckers—use PDB_ROTAMERS for Rosetta packing."
        )
    if chemistry["extra_chiral_centers"] > 0:
        warnings.append(
            f"Sidechain contains {chemistry['extra_chiral_centers']} additional "
            "stereocenter(s) beyond CA; verify explicit stereochemistry in SMILES."
        )
    if natoms_h + 12 >= 75:
        warnings.append(
            f"Large capped dipeptide (~{natoms_h + 12} atoms); Connolly 4-layer ESP "
            "grid may exceed 9,999 points (2I5 fixed-width parser required)."
        )

    ok = len(errors) == 0
    if not ok:
        status = "unsupported"
    elif warnings:
        status = "ready_with_warnings"
    else:
        status = "ready"

    return PreflightReport(
        ok=ok,
        status=status,
        name=name,
        input_source=input_source,
        canonical_smiles=canonical_smiles,
        formula=formula,
        molecular_weight=mw,
        formal_charge=formal_charge,
        expected_charge=charge,
        num_atoms_with_h=natoms_h,
        scaffold=scaffold,
        chemistry=chemistry,
        engines=engines,
        errors=errors,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Residue-agnostic ncAA preflight checker.")
    ap.add_argument("--input", required=True, help="SMILES string or .smi/.sdf path")
    ap.add_argument("--name", default=None, help="3-char residue code (e.g. X01)")
    ap.add_argument("--charge", type=int, default=None)
    ap.add_argument("--chirality", choices=["L", "D", "detect"], default="L")
    ap.add_argument("--protecting-groups", nargs="+", default=[])
    ap.add_argument("--remove-existing-caps", action="store_true")
    ap.add_argument("--opt-basis", default="3-21G")
    ap.add_argument("--esp-basis", default="6-31G*")
    args = ap.parse_args(argv)

    rep = run_preflight(
        raw_input=args.input,
        name=args.name,
        charge=args.charge,
        chirality=args.chirality,
        protecting_groups=args.protecting_groups,
        remove_existing_caps=args.remove_existing_caps,
        opt_basis=args.opt_basis,
        esp_basis=args.esp_basis,
        strict_name=args.name is not None,
    )
    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
