#!/usr/bin/env python3
"""
Whole Linear / Cyclic Peptide SMILES Auto-Decomposer & Multi-ncAA / Covalent-Block Detector.

Combines:
  - RDKit backbone α-peptide amide bond cleavage (preserving exact L/D stereochemistry,
    Proline, N-methylated amides, and sidechain amides like ASN/GLN without false cleavage)
  - Canonical L-AA / D-AA / Published QM+RESP Library (`params/ncaa/`) matching by
    canonical isomeric SMILES
  - Multi-ncAA deduplication & Pep2MARS-inspired covalent sidechain-crosslink block detection
    (disulfide, thioether, lactam, hydrocarbon staple)

Usage (CLI):
  python scripts/ncaa/peptide_smiles_parser.py "<CYCLIC_PEPTIDE_SMILES>"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import preflight  # noqa: E402

# --------------------------------------------------------------------------- #
# Canonical 20 L-amino acids (and common sidechain ionization / tautomer states)
# --------------------------------------------------------------------------- #
CANONICAL_L_SMILES: dict[str, list[str]] = {
    "GLY": ["NCC(=O)O"],
    "ALA": ["C[C@H](N)C(=O)O"],
    "VAL": ["CC(C)[C@H](N)C(=O)O"],
    "LEU": ["CC(C)C[C@H](N)C(=O)O"],
    "ILE": ["CC[C@H](C)[C@H](N)C(=O)O"],
    "MET": ["CSCC[C@H](N)C(=O)O"],
    "PHE": ["N[C@@H](Cc1ccccc1)C(=O)O"],
    "TYR": ["N[C@@H](Cc1ccc(O)cc1)C(=O)O", "N[C@@H](Cc1ccc([O-])cc1)C(=O)O"],
    "TRP": ["N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"],
    "SER": ["N[C@@H](CO)C(=O)O"],
    "THR": ["C[C@@H](O)[C@H](N)C(=O)O"],
    "CYS": ["N[C@@H](CS)C(=O)O", "N[C@@H](C[S-])C(=O)O"],
    "PRO": ["O=C(O)[C@@H]1CCCN1"],
    "ASN": ["NC(=O)C[C@H](N)C(=O)O"],
    "GLN": ["NC(=O)CC[C@H](N)C(=O)O"],
    "ASP": ["N[C@@H](CC(=O)O)C(=O)O", "N[C@@H](CC(=O)[O-])C(=O)O"],
    "GLU": ["N[C@@H](CCC(=O)O)C(=O)O", "N[C@@H](CCC(=O)[O-])C(=O)O"],
    "LYS": ["NCCCC[C@H](N)C(=O)O", "[NH3+]CCCC[C@H](N)C(=O)O"],
    "ARG": ["N=C(N)NCCC[C@H](N)C(=O)O", "NC(=[NH2+])NCCC[C@H](N)C(=O)O"],
    "HIS": [
        "N[C@@H](Cc1cnc[nH]1)C(=O)O",
        "N[C@@H](Cc1c[nH]cn1)C(=O)O",
        "N[C@@H](Cc1c[nH+]c[nH]1)C(=O)O",
    ],
}

CANONICAL_D_SMILES: dict[str, list[str]] = {
    "DALA": ["C[C@@H](N)C(=O)O"],
    "DVAL": ["CC(C)[C@@H](N)C(=O)O"],
    "DLEU": ["CC(C)C[C@@H](N)C(=O)O"],
    "DILE": ["CC[C@@H](C)[C@@H](N)C(=O)O"],
    "DMET": ["CSCC[C@@H](N)C(=O)O"],
    "DPHE": ["N[C@H](Cc1ccccc1)C(=O)O"],
    "DTYR": ["N[C@H](Cc1ccc(O)cc1)C(=O)O"],
    "DTRP": ["N[C@H](Cc1c[nH]c2ccccc12)C(=O)O"],
    "DSER": ["N[C@H](CO)C(=O)O"],
    "DTHR": ["C[C@H](O)[C@@H](N)C(=O)O"],
    "DCYS": ["N[C@H](CS)C(=O)O"],
    "DPRO": ["O=C(O)[C@H]1CCCN1"],
    "DASN": ["NC(=O)C[C@@H](N)C(=O)O"],
    "DGLN": ["NC(=O)CC[C@@H](N)C(=O)O"],
    "DASP": ["N[C@H](CC(=O)O)C(=O)O", "N[C@H](CC(=O)[O-])C(=O)O"],
    "DGLU": ["N[C@H](CCC(=O)O)C(=O)O", "N[C@H](CCC(=O)[O-])C(=O)O"],
    "DLYS": ["NCCCC[C@@H](N)C(=O)O", "[NH3+]CCCC[C@@H](N)C(=O)O"],
    "DARG": ["N=C(N)NCCC[C@@H](N)C(=O)O", "NC(=[NH2+])NCCC[C@@H](N)C(=O)O"],
    "DHIS": [
        "N[C@H](Cc1cnc[nH]1)C(=O)O",
        "N[C@H](Cc1c[nH]cn1)C(=O)O",
        "N[C@H](Cc1c[nH+]c[nH]1)C(=O)O",
    ],
}

# Pre-build canonical isomeric SMILES lookup tables
def _canon_neutral_backbone(smi: str) -> str | None:
    """Canonicalize an α-amino acid SMILES, normalizing zwitterionic backbone [NH3+]/[O-] to neutral."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    # Normalize zwitterionic backbone carboxylate [O-] and backbone [NH3+]/[NH2+] if present
    patt_bb = Chem.MolFromSmarts("[N;H3,H2;+1:1]-[C:2]-[C:3](=[O:4])-[O;-1:5]")
    if patt_bb and rw.HasSubstructMatch(patt_bb):
        m = rw.GetSubstructMatch(patt_bb)
        rw.GetAtomWithIdx(m[0]).SetFormalCharge(0)
        rw.GetAtomWithIdx(m[4]).SetFormalCharge(0)
    else:
        # Also normalize standalone backbone carboxylate or protonated alpha-amine independently
        p_coo = Chem.MolFromSmarts("[N:1]-[C;X4:2]-[C:3](=[O:4])-[O;-1:5]")
        if p_coo:
            for m in rw.GetSubstructMatches(p_coo):
                rw.GetAtomWithIdx(m[4]).SetFormalCharge(0)
        p_nh3 = Chem.MolFromSmarts("[N;H3;+1:1]-[C;X4:2]-[C:3](=[O:4])-[O:5]")
        if p_nh3:
            for m in rw.GetSubstructMatches(p_nh3):
                rw.GetAtomWithIdx(m[0]).SetFormalCharge(0)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return Chem.MolToSmiles(out, isomericSmiles=True, canonical=True)


def _build_lookup(table: dict[str, list[str]]) -> dict[str, str]:
    lut: dict[str, str] = {}
    for code, smis in table.items():
        for s in smis:
            cs = _canon_neutral_backbone(s)
            if cs:
                lut[cs] = code
    return lut


L_AA_LOOKUP = _build_lookup(CANONICAL_L_SMILES)
D_AA_LOOKUP = _build_lookup(CANONICAL_D_SMILES)


_CAPPED_DIPEPTIDE_SMARTS = Chem.MolFromSmarts(
    "[CH3:1][C:2](=[O:3])[N:4][C;X4:5][C:6](=[O:7])[N:8][CH3:9]"
)


def _uncap_ace_nme_mol(mol: Chem.Mol) -> str | None:
    """Strip ACE and NME caps from a capped Ace–ncAA–NMe RDKit Mol and return canonical free-AA SMILES."""
    if mol is None or _CAPPED_DIPEPTIDE_SMARTS is None:
        return None
    m_no_h = Chem.RemoveHs(mol)
    mt = m_no_h.GetSubstructMatch(_CAPPED_DIPEPTIDE_SMARTS)
    if not mt:
        return None
    rw = Chem.RWMol(m_no_h)
    c_ace, n_bb, ca_bb, c_bb, n_nme = mt[1], mt[3], mt[4], mt[5], mt[7]
    for a in rw.GetAtoms():
        a.SetIntProp("_is_ca", 1 if a.GetIdx() == ca_bb else 0)
    if rw.GetBondBetweenAtoms(c_ace, n_bb) is not None:
        rw.RemoveBond(c_ace, n_bb)
    if rw.GetBondBetweenAtoms(c_bb, n_nme) is not None:
        rw.RemoveBond(c_bb, n_nme)
    o_new = rw.AddAtom(Chem.Atom(8))
    rw.GetAtomWithIdx(o_new).SetIntProp("_is_ca", 0)
    rw.AddBond(c_bb, o_new, Chem.BondType.SINGLE)
    na = rw.GetAtomWithIdx(n_bb)
    na.SetNoImplicit(False)
    na.SetNumExplicitHs(0)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        frags = Chem.GetMolFrags(out, asMols=True, sanitizeFrags=True)
    except Exception:
        return None
    for f in frags:
        if any(a.HasProp("_is_ca") and a.GetIntProp("_is_ca") == 1 for a in f.GetAtoms()):
            Chem.AssignStereochemistry(f, cleanIt=True, force=True)
            return _canon_neutral_backbone(Chem.MolToSmiles(f, isomericSmiles=True, canonical=True))
    return None


def _detect_monomer_ld_chirality(smiles: str) -> str:
    """Detect exact L/D α-chirality using 3D CORN rule (immune to CIP R/S inversions like Cys)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "detect"
    patt = Chem.MolFromSmarts("[N;X3,X4:1]-[C;X4:2]-[C;X3:3](=[O:4])-[O:5]")
    mt = mol.GetSubstructMatch(patt) if patt else ()
    if not mt:
        return "detect"
    n_idx, ca_idx, c_idx = mt[0], mt[1], mt[2]
    ca_atom = mol.GetAtomWithIdx(ca_idx)
    if ca_atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
        return "achiral"
    cb_cands = [nb.GetIdx() for nb in ca_atom.GetNeighbors() if nb.GetIdx() not in (n_idx, c_idx) and nb.GetAtomicNum() > 1]
    if len(cb_cands) != 1:
        return "detect"
    cb_idx = cb_cands[0]
    m3 = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(m3, params) != 0:
        return "detect"
    conf = m3.GetConformer()
    def _xyz(idx: int) -> tuple[float, float, float]:
        p = conf.GetAtomPosition(idx)
        return (float(p.x), float(p.y), float(p.z))
    ha_cands = [nb.GetIdx() for nb in m3.GetAtomWithIdx(ca_idx).GetNeighbors() if nb.GetAtomicNum() == 1]
    res = preflight.classify_3d_alpha_chirality(
        _xyz(n_idx), _xyz(ca_idx), _xyz(c_idx), _xyz(cb_idx),
        _xyz(ha_cands[0]) if ha_cands else None,
    )
    ch = (res or {}).get("chirality")
    return ch if ch in ("L", "D") else "detect"


def load_published_ncaa_lookup(params_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Index already-published QM/RESP ncAAs under `params/ncaa/` by canonical isomeric SMILES."""
    root = params_root or (REPO_ROOT / "params" / "ncaa")
    lut: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return lut
    for tdir in sorted(root.iterdir()):
        if not tdir.is_dir():
            continue
        tag = tdir.name.strip().upper()
        has_full = (
            (tdir / f"{tag}.params").is_file()
            and (tdir / f"{tag}_amber.prepin").is_file()
            and (tdir / f"{tag}_amber.frcmod").is_file()
        )
        smi_candidates: list[str] = []
        # 1. Uncap `<TAG>.sdf` (most reliable — always present in published QM/RESP sets!)
        for sdf_p in [tdir / f"{tag}.min.sdf", tdir / f"{tag}.sdf"]:
            if sdf_p.is_file():
                try:
                    m_sdf = Chem.MolFromMolFile(str(sdf_p), removeHs=True)
                    unc = _uncap_ace_nme_mol(m_sdf)
                    if unc:
                        smi_candidates.append(unc)
                except Exception:
                    pass
        # 2. Also check manifest.json & .smi files if present
        manifest_p = tdir / "manifest.json"
        if manifest_p.is_file():
            try:
                man = json.loads(manifest_p.read_text(encoding="utf-8"))
                for k in ("canonical_smiles", "smiles", "input_smiles"):
                    val = man.get(k)
                    if isinstance(val, str) and val.strip():
                        smi_candidates.append(val.strip())
            except Exception:
                pass
        for sf in sorted(tdir.glob("*.smi")) + sorted(tdir.glob("*.smiles")):
            raw = sf.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            if raw:
                smi_candidates.append(raw[0].split()[0].strip())
        for sc in smi_candidates:
            cs = _canon_neutral_backbone(sc)
            if cs:
                lut[cs] = {
                    "tag": tag,
                    "has_qm_resp": has_full,
                    "smiles": cs,
                    "dir": str(tdir),
                }
    return lut


# --------------------------------------------------------------------------- #
# Backbone α-Peptide Bond Identification & Cleavage
# --------------------------------------------------------------------------- #
# Matches an α-amino acid backbone amide bond:
#   N1 - CA1 - C1(=O1) --[peptide bond]-- N2 - CA2 - C2(=O2)
# Only matches single, non-aromatic C1-N2 bonds where both sides are α-amino acid units.
# Sidechain amides (ASN, GLN, sidechain -CONHMe) and sidechain lactams (LYS-ASP) do NOT match!
_PEPTIDE_BOND_SMARTS = Chem.MolFromSmarts(
    "[N;X3,X4;!$([N+](=O)[O-]):1]-[C;X4:2]-[C;X3:3](=[O;X1:4])-[N;X3;H1,H0:5]-[C;X4:6]-[C;X3:7](=[O;X1:8])"
)


# Also matches a single α-amino acid unit's backbone N-CA-C(=O) so we can identify
# backbone amide bonds connecting an α-AA to a non-α backbone monomer (e.g. β/γ/ω-AA or
# CuAAC click-triazole macrocycle linker) WITHOUT ever falsely cleaving sidechain lactams (LYS-ASP)!
_ALPHA_BB_SMARTS = Chem.MolFromSmarts(
    "[N;X3,X4;!$([N+](=O)[O-]):1]-[C;X4:2]-[C;X3:3](=[O;X1:4])"
)


def _find_backbone_peptide_bonds(mol: Chem.Mol) -> list[dict[str, int]]:
    """Return all directed backbone amide bonds (C_prev -> N_next) along α-peptide chains/rings,
    including backbone amide bonds connecting α-amino acids to non-α backbone linkers (β/γ/ω-AAs,
    click-triazole macrocycle linkers), while leaving sidechain amides, ureas, and sidechain
    lactams (LYS-ASP) completely intact.
    """
    if _PEPTIDE_BOND_SMARTS is None:
        return []
    seen_bonds: dict[int, dict[str, int]] = {}
    used_c1: set[int] = set()
    used_n2: set[int] = set()

    # Pass 1: Strict α-AA to α-AA peptide bonds
    for match in mol.GetSubstructMatches(_PEPTIDE_BOND_SMARTS, uniquify=False):
        n1, ca1, c1, o1, n2, ca2, c2, o2 = match
        bond = mol.GetBondBetweenAtoms(c1, n2)
        if bond is None or bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if len({n1, ca1, c1, n2, ca2, c2}) < 6:
            continue
        bidx = bond.GetIdx()
        if bidx not in seen_bonds:
            seen_bonds[bidx] = {
                "bond_idx": bidx,
                "n1": n1,
                "ca1": ca1,
                "c1": c1,
                "o1": o1,
                "n2": n2,
                "ca2": ca2,
                "c2": c2,
                "o2": o2,
                "kind": "alpha_alpha",
            }
            used_c1.add(c1)
            used_n2.add(n2)

    # Pass 2: Macrocycle-ring backbone amides connecting an α-AA backbone N or C(=O)
    # to a non-α backbone monomer/linker (e.g., ω-amino acid, CuAAC click-triazole scaffold).
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    macro_rings = [set(r) for r in atom_rings if len(r) > 12]
    small_rings = [set(r) for r in atom_rings if len(r) <= 8]

    if macro_rings and _ALPHA_BB_SMARTS is not None:
        alpha_c_to_n_ca: dict[int, tuple[int, int, int]] = {}
        alpha_n_to_ca_c: dict[int, tuple[int, int, int]] = {}
        for n_a, ca_a, c_a, o_a in mol.GetSubstructMatches(_ALPHA_BB_SMARTS, uniquify=False):
            # Only consider α-AA backbones whose CA lies on the macrocycle ring
            if any(ca_a in mr for mr in macro_rings):
                alpha_c_to_n_ca.setdefault(c_a, (n_a, ca_a, o_a))
                alpha_n_to_ca_c.setdefault(n_a, (ca_a, c_a, o_a))

        for bond in mol.GetBonds():
            bidx = bond.GetIdx()
            if bidx in seen_bonds or bond.GetIsAromatic() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            # Must sit directly on a macrocycle ring (>12) and NOT inside a small ring (<=8, e.g. urea/lactam)
            if not any(a1 in mr and a2 in mr for mr in macro_rings):
                continue
            if any(a1 in sr and a2 in sr for sr in small_rings):
                continue
            for c_idx, n_idx in ((a1, a2), (a2, a1)):
                ca = mol.GetAtomWithIdx(c_idx)
                na = mol.GetAtomWithIdx(n_idx)
                if ca.GetSymbol() != "C" or na.GetSymbol() != "N":
                    continue
                if c_idx in used_c1 or n_idx in used_n2:
                    continue
                # Must be an amide C(=O)-N (not an ester or imine)
                o_cands = [
                    nb.GetIdx() for nb in ca.GetNeighbors()
                    if nb.GetSymbol() == "O"
                    and mol.GetBondBetweenAtoms(c_idx, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                ]
                if not o_cands:
                    continue
                # At least one side MUST be an α-AA backbone terminus (rejects sidechain LYS-ASP lactams!)
                c_is_alpha_bb = c_idx in alpha_c_to_n_ca
                n_is_alpha_bb = n_idx in alpha_n_to_ca_c
                if not (c_is_alpha_bb or n_is_alpha_bb):
                    continue
                n1_v, ca1_v, _ = alpha_c_to_n_ca.get(c_idx, (-1, -1, -1))
                ca2_v, c2_v, o2_v = alpha_n_to_ca_c.get(n_idx, (-1, -1, -1))
                seen_bonds[bidx] = {
                    "bond_idx": bidx,
                    "n1": n1_v,
                    "ca1": ca1_v,
                    "c1": c_idx,
                    "o1": o_cands[0],
                    "n2": n_idx,
                    "ca2": ca2_v,
                    "c2": c2_v,
                    "o2": o2_v,
                    "kind": "alpha_linker",
                }
                used_c1.add(c_idx)
                used_n2.add(n_idx)
                break

    return list(seen_bonds.values())


def _detect_crosslink_type(frag_mol: Chem.Mol, n_units: int) -> str:
    """Classify the sidechain covalent bridge holding a multi-residue Pep2MARS-style block together."""
    if frag_mol.HasSubstructMatch(Chem.MolFromSmarts("[#16;X2]-[#16;X2]")):
        return "disulfide_bridge"
    if frag_mol.HasSubstructMatch(Chem.MolFromSmarts("[C;X4]-[#16;X2]-[C;X4]")):
        return "thioether_crosslink"
    if frag_mol.HasSubstructMatch(Chem.MolFromSmarts("[C;X3](=O)-[N;X3]")):
        return "sidechain_lactam_or_amide_bridge"
    if frag_mol.HasSubstructMatch(Chem.MolFromSmarts("[C;X3]=[C;X3]")):
        return "hydrocarbon_staple"
    return f"covalent_crosslink_{n_units}res"


def _cleave_and_extract_monomers(
    mol: Chem.Mol,
    peptide_bonds: list[dict[str, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Cleave backbone peptide/linker amide bonds, restore free -COOH / -NH, and order sequence."""
    work = Chem.RWMol(mol)
    for a in work.GetAtoms():
        a.SetIntProp("_orig_idx", a.GetIdx())

    # Track α-carbons & all cleaved amide endpoints (C1 -> N2)
    all_cas: set[int] = set()
    for pb in peptide_bonds:
        if pb["ca1"] >= 0:
            all_cas.add(pb["ca1"])
        if pb["ca2"] >= 0:
            all_cas.add(pb["ca2"])

    # Break each directed backbone bond (c1 -> n2) and restore -OH on c1 and H on n2
    for pb in peptide_bonds:
        c1 = pb["c1"]
        n2 = pb["n2"]
        if work.GetBondBetweenAtoms(c1, n2) is not None:
            work.RemoveBond(c1, n2)
            o_idx = work.AddAtom(Chem.Atom(8))  # -OH oxygen
            work.GetAtomWithIdx(o_idx).SetIntProp("_orig_idx", -1)
            work.AddBond(c1, o_idx, Chem.BondType.SINGLE)
            n_atom = work.GetAtomWithIdx(n2)
            n_atom.SetNoImplicit(False)
            n_atom.SetNumExplicitHs(0)

    cleaved = work.GetMol()
    Chem.SanitizeMol(cleaved)
    Chem.AssignStereochemistry(cleaved, cleanIt=True, force=True)

    frags = Chem.GetMolFrags(cleaved, asMols=True, sanitizeFrags=True)

    # Map every original atom index -> fragment index, and collect per-fragment α-CAs & termini
    orig_to_frag: dict[int, int] = {}
    frag_orig_atoms: dict[int, list[int]] = defaultdict(list)
    frag_cas: dict[int, list[int]] = defaultdict(list)
    for f_idx, fmol in enumerate(frags):
        Chem.AssignStereochemistry(fmol, cleanIt=True, force=True)
        for a in fmol.GetAtoms():
            oid = a.GetIntProp("_orig_idx") if a.HasProp("_orig_idx") else -1
            if oid >= 0:
                orig_to_frag[oid] = f_idx
                frag_orig_atoms[f_idx].append(oid)
                if oid in all_cas:
                    frag_cas[f_idx].append(oid)

    # Build directed monomer-level edges across cleaved bonds (c1_frag -> n2_frag)
    # Note: a multi-residue covalent block (like CYS-S-S-CYS) has >1 CA in the same fragment;
    # we keep per-unit nodes (each CA, or the fragment itself for non-α linkers without CA)
    unit_nodes: list[tuple[int, int]] = []  # (frag_idx, anchor_orig_idx)
    c1_to_node: dict[int, tuple[int, int]] = {}
    n2_to_node: dict[int, tuple[int, int]] = {}
    node_lower_n: dict[tuple[int, int], int] = {}
    node_upper_c: dict[tuple[int, int], int] = {}

    # Register α-AA units (keyed by (f_idx, ca_oid)) and non-α linker units (keyed by (f_idx, -1))
    seen_nodes: set[tuple[int, int]] = set()
    for pb in peptide_bonds:
        f1 = orig_to_frag[pb["c1"]]
        f2 = orig_to_frag[pb["n2"]]
        node1 = (f1, pb["ca1"] if pb["ca1"] >= 0 else -1)
        node2 = (f2, pb["ca2"] if pb["ca2"] >= 0 else -1)
        for nd in (node1, node2):
            if nd not in seen_nodes:
                seen_nodes.add(nd)
                unit_nodes.append(nd)
        c1_to_node[pb["c1"]] = node1
        n2_to_node[pb["n2"]] = node2
        node_upper_c[node1] = pb["c1"]
        node_lower_n[node2] = pb["n2"]

    next_node: dict[tuple[int, int], tuple[int, int]] = {}
    prev_node: dict[tuple[int, int], tuple[int, int]] = {}
    for pb in peptide_bonds:
        n1 = c1_to_node[pb["c1"]]
        n2 = n2_to_node[pb["n2"]]
        next_node[n1] = n2
        prev_node[n2] = n1

    # Walk directed backbone graph
    starts = [nd for nd in sorted(unit_nodes) if nd not in prev_node]
    ordered_nodes: list[tuple[int, int]] = []
    visited: set[tuple[int, int]] = set()
    is_backbone_cycle = False

    if starts:
        for st in starts:
            cur: tuple[int, int] | None = st
            while cur is not None and cur not in visited:
                visited.add(cur)
                ordered_nodes.append(cur)
                cur = next_node.get(cur)
    elif unit_nodes:
        # Head-to-tail macrocycle! Prefer starting at an α-AA whose predecessor is ALSO an α-AA
        # (so any non-α backbone linker sits strictly interior, positions 2..N-1, making Rosetta
        # PeptideCyclizeMover and pose_from_pdb cutpoint_neighbour checks 100% happy!).
        alpha_nodes = [nd for nd in sorted(unit_nodes) if nd[1] >= 0]
        start_nd = alpha_nodes[0] if alpha_nodes else min(unit_nodes)
        linker_nodes = [nd for nd in unit_nodes if nd[1] < 0]
        if linker_nodes:
            # Find a node where both node AND prev_node are α-AAs (cutpoint between two α-AAs!)
            for cand in alpha_nodes:
                prv = prev_node.get(cand)
                if prv is not None and prv[1] >= 0:
                    start_nd = cand
                    break
        cur = start_nd
        while cur is not None and cur not in visited:
            visited.add(cur)
            ordered_nodes.append(cur)
            cur = next_node.get(cur)
        if cur == start_nd and len(ordered_nodes) == len(unit_nodes):
            is_backbone_cycle = True

    for nd in sorted(unit_nodes):
        if nd not in visited:
            ordered_nodes.append(nd)

    # Detect multi-residue covalent blocks (fragments containing >1 α-AA unit, e.g. disulfide/lactam)
    covalent_blocks: list[dict[str, Any]] = []
    frag_to_block_id: dict[int, str] = {}
    block_counter = 0
    for f_idx, cas in frag_cas.items():
        if len(cas) > 1:
            block_counter += 1
            bid = f"BLK{block_counter}"
            frag_to_block_id[f_idx] = bid
            fmol = frags[f_idx]
            positions = [i + 1 for i, (fi, _ca) in enumerate(ordered_nodes) if fi == f_idx]
            covalent_blocks.append({
                "block_id": bid,
                "positions": sorted(positions),
                "n_residues_in_block": len(cas),
                "bridge_type": _detect_crosslink_type(fmol, len(cas)),
                "block_smiles": Chem.MolToSmiles(fmol, isomericSmiles=True, canonical=True),
                "formal_charge": int(Chem.GetFormalCharge(fmol)),
            })

    if is_backbone_cycle and not covalent_blocks:
        topology = "cyclic"
    elif is_backbone_cycle and covalent_blocks:
        topology = "bicyclic_crosslinked"
    elif covalent_blocks:
        topology = "cyclic_crosslinked"
    else:
        topology = "linear"

    monomer_entries: list[dict[str, Any]] = []
    for pos, nd in enumerate(ordered_nodes, start=1):
        f_idx, ca_oid = nd
        fmol = frags[f_idx]
        smi = Chem.MolToSmiles(fmol, isomericSmiles=True, canonical=True)
        norm_smi = _canon_neutral_backbone(smi) or smi
        is_block = f_idx in frag_to_block_id
        is_non_alpha_linker = (ca_oid < 0 and not is_block)

        # Check N-methylation on backbone N (N(CH3)-CA-C(=O)O, not Proline)
        is_nme = False
        if not is_block and not is_non_alpha_linker:
            p_nme = Chem.MolFromSmarts("[CH3]-[N;H1;!R]-[C;X4]-[C;X3](=O)[O]")
            if p_nme and fmol.HasSubstructMatch(p_nme):
                is_nme = True

        monomer_entries.append({
            "position": pos,
            "frag_idx": f_idx,
            "smiles": smi,
            "norm_smiles": norm_smi,
            "formal_charge": int(Chem.GetFormalCharge(fmol)),
            "is_n_methyl": is_nme,
            "is_non_alpha_linker": is_non_alpha_linker,
            "orig_atom_indices": sorted(frag_orig_atoms[f_idx]),
            "lower_n_orig_idx": node_lower_n.get(nd),
            "upper_c_orig_idx": node_upper_c.get(nd),
            "covalent_block_id": frag_to_block_id.get(f_idx),
        })

    return monomer_entries, covalent_blocks, topology


def _allocate_ncaa_tag(used_tags: set[str], counter: int) -> tuple[str, int]:
    """Allocate a clean 3-character uppercase Rosetta/AMBER residue tag (X01, X02, ...)."""
    while True:
        cand = f"X{counter:02d}" if counter < 100 else f"Z{counter - 100:02d}"
        counter += 1
        if cand not in used_tags and cand not in CANONICAL_L_SMILES:
            used_tags.add(cand)
            return cand, counter


def decompose_peptide_smiles(
    peptide_smiles: str,
    params_root: Path | None = None,
    treat_d_aa_as_ncaa: bool = False,
) -> dict[str, Any]:
    """Parse a whole linear or cyclic peptide SMILES and detect all canonical & ncAA residues.

    Returns a structured dict with:
      - ok, topology, n_residues, sequence
      - residues: ordered list of residue classifications
      - unique_novel_ncaas: deduplicated list of novel ncAAs ready for Step 1 Psi4 QM + PyRESP
      - reused_published_ncaas: published QM/RESP ncAAs matched automatically
      - covalent_blocks: Pep2MARS-style multi-residue crosslinked blocks (if any)
      - warnings, errors
    """
    raw = (peptide_smiles or "").strip()
    if not raw:
        return {"ok": False, "error": "Empty SMILES string."}

    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return {"ok": False, "error": "RDKit could not parse the provided SMILES string."}

    pbonds = _find_backbone_peptide_bonds(mol)
    if not pbonds:
        return {
            "ok": False,
            "error": (
                "No backbone α-peptide amide bonds detected. If this is a single amino acid, "
                "use Single ncAA SMILES mode instead."
            ),
        }

    monomers, covalent_blocks, topology = _cleave_and_extract_monomers(mol, pbonds)
    pub_lookup = load_published_ncaa_lookup(params_root)

    used_tags: set[str] = set(CANONICAL_L_SMILES.keys()) | {v["tag"] for v in pub_lookup.values()}
    novel_smi_to_tag: dict[str, str] = {}
    novel_records: dict[str, dict[str, Any]] = {}
    reused_published: dict[str, dict[str, Any]] = {}
    tag_counter = 1

    residues_out: list[dict[str, Any]] = []
    warnings: list[str] = []

    if covalent_blocks:
        for blk in covalent_blocks:
            warnings.append(
                f"Detected covalent crosslink block {blk['block_id']} ({blk['bridge_type']}) spanning "
                f"positions {blk['positions']}. Like Pep2MARS, non-amide sidechain bridges cannot be "
                f"split into independent monomers and require dedicated linked-block parameterization."
            )

    for m in monomers:
        pos = m["position"]
        norm_smi = m["norm_smiles"]
        raw_smi = m["smiles"]
        bid = m["covalent_block_id"]

        if bid is not None:
            residues_out.append({
                "position": pos,
                "tag": bid,
                "status": "covalent_block",
                "label": f"Crosslinked Block ({bid})",
                "smiles": raw_smi,
                "chirality": "detect",
                "formal_charge": m["formal_charge"],
                "is_n_methyl": m["is_n_methyl"],
                "covalent_block_id": bid,
                "needs_qm_resp": True,
            })
            continue

        if norm_smi in L_AA_LOOKUP:
            code = L_AA_LOOKUP[norm_smi]
            residues_out.append({
                "position": pos,
                "tag": code,
                "status": "canonical_L",
                "label": f"Canonical L-{code}",
                "smiles": raw_smi,
                "chirality": "L" if code != "GLY" else "achiral",
                "formal_charge": m["formal_charge"],
                "is_n_methyl": False,
                "is_non_alpha_linker": False,
                "orig_atom_indices": m.get("orig_atom_indices", []),
                "lower_n_orig_idx": m.get("lower_n_orig_idx"),
                "upper_c_orig_idx": m.get("upper_c_orig_idx"),
                "covalent_block_id": None,
                "needs_qm_resp": False,
            })
        elif (not treat_d_aa_as_ncaa) and (norm_smi in D_AA_LOOKUP):
            code = D_AA_LOOKUP[norm_smi]
            residues_out.append({
                "position": pos,
                "tag": code,
                "status": "canonical_D",
                "label": f"Canonical D-AA ({code})",
                "smiles": raw_smi,
                "chirality": "D",
                "formal_charge": m["formal_charge"],
                "is_n_methyl": False,
                "is_non_alpha_linker": False,
                "orig_atom_indices": m.get("orig_atom_indices", []),
                "lower_n_orig_idx": m.get("lower_n_orig_idx"),
                "upper_c_orig_idx": m.get("upper_c_orig_idx"),
                "covalent_block_id": None,
                "needs_qm_resp": False,
            })
            warnings.append(
                f"Position {pos} is canonical D-amino acid {code} (natively supported in Rosetta; "
                f"check AMBER D-AA template or enable 'Treat D-AAs as ncAA' to parameterize via QM+RESP)."
            )
        elif norm_smi in pub_lookup:
            pub = pub_lookup[norm_smi]
            tag = pub["tag"]
            reused_published[tag] = pub
            residues_out.append({
                "position": pos,
                "tag": tag,
                "status": "published_qm_resp" if pub["has_qm_resp"] else "published_partial",
                "label": f"Published QM/RESP ({tag})",
                "smiles": raw_smi,
                "chirality": "detect",
                "formal_charge": m["formal_charge"],
                "is_n_methyl": m["is_n_methyl"],
                "is_non_alpha_linker": bool(m.get("is_non_alpha_linker")),
                "orig_atom_indices": m.get("orig_atom_indices", []),
                "lower_n_orig_idx": m.get("lower_n_orig_idx"),
                "upper_c_orig_idx": m.get("upper_c_orig_idx"),
                "covalent_block_id": None,
                "published_tag": tag,
                "needs_qm_resp": not pub["has_qm_resp"],
            })
        else:
            # Novel ncAA — deduplicate identical monomers across the ring
            if norm_smi in novel_smi_to_tag:
                tag = novel_smi_to_tag[norm_smi]
                novel_records[tag]["positions"].append(pos)
            else:
                tag, tag_counter = _allocate_ncaa_tag(used_tags, tag_counter)
                novel_smi_to_tag[norm_smi] = tag
                # Run preflight + 3D CORN chirality detection on the extracted monomer
                pf_dict: dict[str, Any] = {}
                detected_chir = _detect_monomer_ld_chirality(raw_smi)
                scaffold_cls = "unknown"
                pf_ok = True
                pf_errors: list[str] = []
                try:
                    pf = preflight.run_preflight(
                        raw_input=raw_smi,
                        name=tag,
                        charge=None,
                        chirality=detected_chir if detected_chir in ("L", "D") else "detect",
                        protecting_groups=[],
                        remove_existing_caps=False,
                        strict_name=True,
                    )
                    pf_ok = pf.ok
                    pf_errors = list(pf.errors)
                    scaffold_cls = pf.scaffold.get("scaffold_class", "unknown")
                    pf_dict = {
                        "status": pf.status,
                        "formula": pf.formula,
                        "molecular_weight": pf.molecular_weight,
                        "formal_charge": pf.formal_charge,
                        "scaffold_class": scaffold_cls,
                        "opt_basis": pf.engines.get("recommended_opt_basis"),
                        "esp_basis": pf.engines.get("recommended_esp_basis"),
                        "errors": pf_errors,
                        "warnings": list(pf.warnings),
                    }
                except Exception as exc:
                    pf_ok = False
                    pf_errors = [str(exc)]
                novel_records[tag] = {
                    "tag": tag,
                    "smiles": raw_smi,
                    "norm_smiles": norm_smi,
                    "positions": [pos],
                    "chirality": detected_chir,
                    "formal_charge": pf_dict.get("formal_charge", m["formal_charge"]),
                    "is_n_methyl": m["is_n_methyl"],
                    "is_non_alpha_linker": bool(m.get("is_non_alpha_linker")),
                    "scaffold_class": "NON_ALPHA_LINKER" if m.get("is_non_alpha_linker") else scaffold_cls,
                    "preflight_ok": pf_ok,
                    "preflight": pf_dict,
                }
            rec = novel_records[tag]
            residues_out.append({
                "position": pos,
                "tag": tag,
                "status": "novel_ncaa",
                "label": f"Non-α Backbone Linker ({tag})" if m.get("is_non_alpha_linker") else f"Novel ncAA ({tag})",
                "smiles": raw_smi,
                "chirality": rec["chirality"],
                "formal_charge": rec["formal_charge"],
                "is_n_methyl": m["is_n_methyl"],
                "is_non_alpha_linker": bool(m.get("is_non_alpha_linker")),
                "orig_atom_indices": m.get("orig_atom_indices", []),
                "lower_n_orig_idx": m.get("lower_n_orig_idx"),
                "upper_c_orig_idx": m.get("upper_c_orig_idx"),
                "covalent_block_id": None,
                "needs_qm_resp": True,
            })

    seq_core = "-".join(r["tag"] for r in residues_out)
    sequence = f"cyclo({seq_core})" if topology in ("cyclic", "bicyclic_crosslinked") else seq_core

    return {
        "ok": True,
        "input_smiles": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
        "topology": topology,
        "n_residues": len(residues_out),
        "sequence": sequence,
        "residues": residues_out,
        "unique_novel_ncaas": list(novel_records.values()),
        "reused_published_ncaas": list(reused_published.values()),
        "covalent_blocks": covalent_blocks,
        "n_canonical": sum(1 for r in residues_out if r["status"] in ("canonical_L", "canonical_D")),
        "n_published_ncaa": sum(1 for r in residues_out if r["status"] == "published_qm_resp"),
        "n_novel_ncaa_positions": sum(1 for r in residues_out if r["status"] == "novel_ncaa"),
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Decompose a whole cyclic/linear peptide SMILES into canonical + ncAA monomers.")
    ap.add_argument("smiles", help="Whole peptide SMILES string")
    ap.add_argument("--treat-d-aa-as-ncaa", action="store_true", help="Flag canonical D-AAs as novel ncAAs for custom QM+RESP")
    args = ap.parse_args()
    res = decompose_peptide_smiles(args.smiles, treat_d_aa_as_ncaa=args.treat_d_aa_as_ncaa)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
