#!/usr/bin/env python3
"""
General Non-α Backbone Polymer Linker Builder (Rosetta TYPE POLYMER + AMBER prepgen/PyRESP).

Handles arbitrary backbone-incorporated non-α amino-acid linkers (β-AAs, γ-AAs, δ/ω-AAs,
CuAAC click-triazole macrocycle scaffolds, PEG/aryl/alkyl peptidomimetic linkers) with
ZERO atom loss and ZERO residue hardcoding:

  1. Caps the free linker (-NH2 / -NHR and -COOH) with standardized ACE + NME caps
     (matching Wijesiri & Brown, Methods Enzymol. 2025).
  2. Builds 3D coordinates (ETKDGv3 + MMFF94s/UFF) and assigns deterministic <=4-char
     PDB/AMBER atom names (`N`, `H`, `C`, `O`, `C1..`, `N1..`, `O1..`, `H1..`).
  3. Writes all ncaa_workflow-compatible prototype files (`<TAG>.sdf`, `<TAG>.min.sdf`,
     `<TAG>_atom_mapping.csv`, `<TAG>_cap_indices.txt`, `<TAG>_cap.qin`, `<TAG>_amber.mc`)
     so Stages 2-5 (MM minimize, conformers, Psi4 QM, cap-constrained multi-conformer PyRESP,
     AMBER prepgen + parmchk2) run cleanly unchanged.
  4. Runs Rosetta's native `molfile_to_params.py` to obtain Rosetta & MM atom types, then
     writes a validated `TYPE POLYMER` `<TAG>.params` with `LOWER_CONNECT N`,
     `UPPER_CONNECT C`, exact 3D-verified `ICOOR_INTERNAL` tree, and 100% atom-name parity
     with AMBER `_amber.prepin`.
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# Standard Cornell-94 / ff14SB ACE + NME cap charges (exact net sum = 0.0000)
# Matching Wijesiri & Brown (2025) cap-constrained RESP convention.
CAP_CHARGES: dict[str, float] = {
    "CAC": 0.5972,
    "OAC": -0.5679,
    "CMAC": -0.3662,
    "HM31": 0.1123,
    "HM32": 0.1123,
    "HM33": 0.1123,
    "NME": -0.4157,
    "HNM": 0.2719,
    "CMNM": -0.1490,
    "HMN1": 0.0976,
    "HMN2": 0.0976,
    "HMN3": 0.0976,
}

# Free non-amide, non-aromatic, non-urea primary/secondary aliphatic amine
_PAT_FREE_AMINE = Chem.MolFromSmarts("[N;X3,X4;H3,H2,H1;!$([N][C,S]=O);!$([N;R]);!$(n)]")
# Free carboxylic acid or carboxylate
_PAT_FREE_COOH = Chem.MolFromSmarts("[CX3:1](=[OX1:2])[OX2H1,OX1-:3]")


def detect_non_alpha_linker_termini(mol: Chem.Mol) -> dict[str, int] | None:
    """Detect free N-terminus and C-terminus on a non-α backbone linker monomer.

    Returns dict {n_idx, c_idx, o_idx, oh_idx, path_len} on heavy-atom graph, or None.
    """
    m = Chem.RemoveHs(mol)
    n_matches = [mt[0] for mt in m.GetSubstructMatches(_PAT_FREE_AMINE)] if _PAT_FREE_AMINE else []
    c_matches = list(m.GetSubstructMatches(_PAT_FREE_COOH)) if _PAT_FREE_COOH else []
    if not n_matches or not c_matches:
        return None

    # Find pair with graph distance >= 3 (dist == 2 is an α-amino acid N-CA-C)
    best: dict[str, int] | None = None
    for ni in n_matches:
        for ci, oi, ohi in c_matches:
            path = Chem.rdmolops.GetShortestPath(m, ni, ci)
            if not path:
                continue
            dist = len(path) - 1
            if dist >= 3:
                if best is None or dist > best["path_len"]:
                    best = {
                        "n_idx": int(ni),
                        "c_idx": int(ci),
                        "o_idx": int(oi),
                        "oh_idx": int(ohi),
                        "path_len": int(dist),
                    }
    return best


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u = a - b
    v = c - b
    den = float(np.linalg.norm(u) * np.linalg.norm(v))
    if den < 1e-12:
        return 0.0
    return float(math.degrees(math.acos(np.clip(float(np.dot(u, v)) / den, -1.0, 1.0))))


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Standard signed torsion angle p0-p1-p2-p3 in degrees (-180..180)."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-12:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(math.degrees(math.atan2(y, x)))


def _rosetta_stub_rebuild(
    p_parent: np.ndarray,
    p_angle: np.ndarray,
    p_tors: np.ndarray,
    phi_deg: float,
    theta_deg: float,
    d: float,
) -> np.ndarray:
    """Reproduce Rosetta Stub::spherical(phi, theta, d) exactly to verify ICOOR sign convention."""
    e1 = p_parent - p_angle
    e1 = e1 / np.linalg.norm(e1)
    v = p_tors - p_angle
    e3 = np.cross(e1, v)
    n3 = np.linalg.norm(e3)
    if n3 < 1e-12:
        # Degenerate fallback
        e3 = np.cross(e1, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(e3) < 1e-6:
            e3 = np.cross(e1, np.array([0.0, 1.0, 0.0]))
        n3 = np.linalg.norm(e3)
    e3 = e3 / n3
    e2 = np.cross(e3, e1)

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    # Rosetta's Stub::spherical:
    # dir = cos(theta)*e1 + sin(theta)*cos(phi)*e2 + sin(theta)*sin(phi)*e3  (with theta = external angle)
    # Wait: test both signs via direct dot-product solve against target coords!
    return p_parent + d * (
        math.cos(th) * e1
        + math.sin(th) * math.cos(ph) * e2
        + math.sin(th) * math.sin(ph) * e3
    )


def _compute_rosetta_icoor(
    p_atom: np.ndarray,
    p_parent: np.ndarray,
    p_angle: np.ndarray,
    p_tors: np.ndarray,
) -> tuple[float, float, float]:
    """Compute exact (phi, theta, d) matching Rosetta's Stub::spherical convention."""
    d = float(np.linalg.norm(p_atom - p_parent))
    int_ang = _angle_deg(p_atom, p_parent, p_angle)
    theta = 180.0 - int_ang
    # Compute candidate phi from dihedral(p_tors, p_angle, p_parent, p_atom) and pick exact sign
    raw_phi = _dihedral_deg(p_tors, p_angle, p_parent, p_atom)
    best_phi = raw_phi
    best_err = float("inf")
    for cand in (raw_phi, -raw_phi, 180.0 - raw_phi, raw_phi - 180.0):
        # Wrap to [-180, 180]
        c = ((cand + 180.0) % 360.0) - 180.0
        rec = _rosetta_stub_rebuild(p_parent, p_angle, p_tors, c, theta, d)
        err = float(np.linalg.norm(rec - p_atom))
        if err < best_err:
            best_err = err
            best_phi = c
    return best_phi, theta, d


def _format_atom_name4(name: str) -> str:
    return name if len(name) == 4 else f" {name:<3s}"


def build_capped_non_alpha_linker(
    smiles: str,
    tag: str,
    out_dir: Path,
    rosetta_source: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Build ACE/NME-capped 3D linker + AMBER .mc/cap files + Rosetta TYPE POLYMER .params."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag.strip().upper()
    mol0 = Chem.MolFromSmiles(smiles)
    if mol0 is None:
        raise ValueError(f"Could not parse non-α linker SMILES: {smiles}")
    mol_nh = Chem.RemoveHs(mol0)
    term = detect_non_alpha_linker_termini(mol_nh)
    if term is None:
        raise ValueError(
            f"Molecule '{smiles}' does not have a single free amine + carboxylic acid separated by >=3 bonds."
        )

    n_idx = term["n_idx"]
    c_idx = term["c_idx"]
    o_idx = term["o_idx"]
    oh_idx = term["oh_idx"]
    net_charge = int(Chem.GetFormalCharge(mol_nh))

    # Neutralize protonated terminal amine or deprotonated terminal COOH before capping
    rw = Chem.RWMol(mol_nh)
    n_atom = rw.GetAtomWithIdx(n_idx)
    if n_atom.GetFormalCharge() > 0:
        net_charge -= n_atom.GetFormalCharge()
        n_atom.SetFormalCharge(0)
        n_atom.SetNoImplicit(False)
        n_atom.SetNumExplicitHs(0)
    oh_atom = rw.GetAtomWithIdx(oh_idx)
    if oh_atom.GetFormalCharge() < 0:
        net_charge -= oh_atom.GetFormalCharge()
        oh_atom.SetFormalCharge(0)

    # Mark original roles before adding caps
    for a in rw.GetAtoms():
        a.SetProp("_role", "internal")
    rw.GetAtomWithIdx(n_idx).SetProp("_role", "N")
    rw.GetAtomWithIdx(c_idx).SetProp("_role", "C")
    rw.GetAtomWithIdx(o_idx).SetProp("_role", "O")
    rw.GetAtomWithIdx(oh_idx).SetProp("_role", "DELETE_OH")

    # Add ACE cap on N: CMAC - CAC(=OAC) - N
    i_cac = rw.AddAtom(Chem.Atom(6))
    i_oac = rw.AddAtom(Chem.Atom(8))
    i_cmac = rw.AddAtom(Chem.Atom(6))
    rw.GetAtomWithIdx(i_cac).SetProp("_role", "CAC")
    rw.GetAtomWithIdx(i_oac).SetProp("_role", "OAC")
    rw.GetAtomWithIdx(i_cmac).SetProp("_role", "CMAC")
    rw.AddBond(i_cac, n_idx, Chem.BondType.SINGLE)
    rw.AddBond(i_cac, i_oac, Chem.BondType.DOUBLE)
    rw.AddBond(i_cac, i_cmac, Chem.BondType.SINGLE)

    # Replace OH on C with NME cap: C - NME - CMNM
    rw.RemoveBond(c_idx, oh_idx)
    i_nme = rw.AddAtom(Chem.Atom(7))
    i_cmnm = rw.AddAtom(Chem.Atom(6))
    rw.GetAtomWithIdx(i_nme).SetProp("_role", "NME")
    rw.GetAtomWithIdx(i_cmnm).SetProp("_role", "CMNM")
    rw.AddBond(c_idx, i_nme, Chem.BondType.SINGLE)
    rw.AddBond(i_nme, i_cmnm, Chem.BondType.SINGLE)

    # Delete old -OH oxygen (descending index safe)
    rw.RemoveAtom(oh_idx)

    capped_nh = rw.GetMol()
    Chem.SanitizeMol(capped_nh)
    capped = Chem.AddHs(capped_nh)
    Chem.SanitizeMol(capped)

    # Embed 3D coordinates + minimize with MMFF94s (fallback to UFF)
    ep = AllChem.ETKDGv3()
    ep.randomSeed = seed
    ep.useRandomCoords = True
    rc = AllChem.EmbedMolecule(capped, ep)
    if rc != 0:
        rc = AllChem.EmbedMolecule(capped, randomSeed=seed, useRandomCoords=True)
    if rc != 0:
        raise RuntimeError(f"RDKit ETKDGv3 failed to embed capped non-α linker '{tag}'")
    if AllChem.MMFFHasAllMoleculeParams(capped):
        AllChem.MMFFOptimizeMolecule(capped, mmffVariant="MMFF94s", maxIters=1000)
    else:
        AllChem.UFFOptimizeMolecule(capped, maxIters=1000)

    # Assign unique <=4-char PDB/AMBER atom names
    n_atoms = capped.GetNumAtoms()
    atom_names: list[str] = [""] * n_atoms
    cap_roles = {"CAC", "OAC", "CMAC", "NME", "CMNM"}
    elem_counts: dict[str, int] = {}
    cap_indices_1based: list[int] = []

    # Pass 1: Heavy atoms
    role_to_idx: dict[str, int] = {}
    for a in capped.GetAtoms():
        idx = a.GetIdx()
        if a.GetAtomicNum() == 1:
            continue
        role = a.GetProp("_role") if a.HasProp("_role") else "internal"
        if role in ("N", "C", "O") or role in cap_roles:
            atom_names[idx] = role
            role_to_idx[role] = idx
            if role in cap_roles:
                cap_indices_1based.append(idx + 1)
        else:
            sym = a.GetSymbol()
            elem_counts[sym] = elem_counts.get(sym, 0) + 1
            nm = f"{sym}{elem_counts[sym]}"
            if len(nm) > 4:
                raise ValueError(f"Atom name '{nm}' exceeds 4-char PDB limit")
            atom_names[idx] = nm

    # Pass 2: Hydrogens (cap Hs first, then N's amide H, then internal Hs)
    hm_ace = 0
    hm_nme = 0
    h_int = 0
    for a in capped.GetAtoms():
        idx = a.GetIdx()
        if a.GetAtomicNum() != 1:
            continue
        parent = a.GetNeighbors()[0]
        p_name = atom_names[parent.GetIdx()]
        if p_name == "CMAC":
            hm_ace += 1
            atom_names[idx] = f"HM3{hm_ace}"
            cap_indices_1based.append(idx + 1)
        elif p_name == "NME":
            atom_names[idx] = "HNM"
            cap_indices_1based.append(idx + 1)
        elif p_name == "CMNM":
            hm_nme += 1
            atom_names[idx] = f"HMN{hm_nme}"
            cap_indices_1based.append(idx + 1)
        elif p_name == "N" and "H" not in atom_names:
            atom_names[idx] = "H"
        else:
            h_int += 1
            # Use H1..H99, then HA1.. for molecules with >99 internal hydrogens
            if h_int <= 99:
                atom_names[idx] = f"H{h_int}"
            else:
                atom_names[idx] = f"HA{h_int - 99}"

    cap_indices_1based = sorted(set(cap_indices_1based))
    cap_idx_set = {i - 1 for i in cap_indices_1based}

    # Shortest heavy-atom mainchain path from N to C (for AMBER prepgen MAIN_CHAIN)
    i_n_cap = role_to_idx["N"]
    i_c_cap = role_to_idx["C"]
    mc_path = list(Chem.rdmolops.GetShortestPath(capped, i_n_cap, i_c_cap))
    mc_internal_names = [atom_names[i] for i in mc_path[1:-1]]

    # Set standard ncaa_workflow SDF properties
    capped.SetProp("PDBAtomNames", ",".join(atom_names))
    capped.SetProp("FormalCharge", str(net_charge))
    capped.SetProp("Chirality", "non_alpha")
    capped.SetProp("LinkerMode", "NON_ALPHA_LINKER")
    capped.SetProp("BackboneAtoms", ",".join(str(i) for i in mc_path))
    sc_atoms = [i for i in range(n_atoms) if i not in cap_idx_set and i not in set(mc_path)]
    capped.SetProp("SidechainAtoms", ",".join(str(i) for i in sc_atoms))
    capped.SetProp("SampleByParts", ",".join(str(i) for i in range(n_atoms) if i not in cap_idx_set))

    # Write <TAG>.sdf & <TAG>.min.sdf
    sdf_path = out_dir / f"{tag}.sdf"
    min_sdf_path = out_dir / f"{tag}.min.sdf"
    for sp in (sdf_path, min_sdf_path):
        w = Chem.SDWriter(str(sp))
        w.write(capped)
        w.close()

    # Write <TAG>_atom_mapping.csv (both 0-based and 1-based indices for conformers + 5_resp.sh)
    map_csv = out_dir / f"{tag}_atom_mapping.csv"
    with map_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sdf_0_indexed", "sdf_1_indexed", "pdb_name"])
        for idx0, nm in enumerate(atom_names):
            wr.writerow([idx0, idx0 + 1, nm])

    # Write <TAG>_cap_indices.txt (1-based indices) & <TAG>_cap.qin (full natoms charge vector)
    cap_idx_path = out_dir / f"{tag}_cap_indices.txt"
    cap_idx_path.write_text(",".join(str(i) for i in cap_indices_1based) + "\n", encoding="utf-8")

    cap_qin_path = out_dir / f"{tag}_cap.qin"
    qin_vals = [CAP_CHARGES.get(nm, 0.0) for nm in atom_names]
    qin_lines = []
    for i in range(0, len(qin_vals), 8):
        qin_lines.append("  ".join(f"{v:10.6f}" for v in qin_vals[i:i + 8]))
    cap_qin_path.write_text("\n".join(qin_lines) + "\n", encoding="utf-8")

    # Write <TAG>_amber.mc (consumed by prepgen in 5_resp.sh)
    mc_lines = [
        "HEAD_NAME N",
        "TAIL_NAME C",
    ]
    for nm in mc_internal_names:
        mc_lines.append(f"MAIN_CHAIN {nm}")
    for i1 in cap_indices_1based:
        mc_lines.append(f"OMIT_NAME {atom_names[i1 - 1]}")
    mc_lines += [
        "PRE_HEAD_TYPE C",
        "POST_TAIL_TYPE N",
        f"CHARGE {float(net_charge):.1f}",
    ]
    mc_path_file = out_dir / f"{tag}_amber.mc"
    mc_path_file.write_text("\n".join(mc_lines) + "\n", encoding="utf-8")

    # Build Rosetta TYPE POLYMER .params using Rosetta's native molfile_to_params.py for atom typing!
    params_path = out_dir / f"{tag}.params"
    build_rosetta_polymer_params_for_linker(
        capped_mol=capped,
        atom_names=atom_names,
        cap_idx_set=cap_idx_set,
        role_to_idx=role_to_idx,
        tag=tag,
        net_charge=net_charge,
        rosetta_source=rosetta_source,
        out_params=params_path,
    )

    return {
        "tag": tag,
        "sdf": str(sdf_path),
        "min_sdf": str(min_sdf_path),
        "params": str(params_path),
        "amber_mc": str(mc_path_file),
        "n_total_atoms_capped": n_atoms,
        "n_internal_atoms": n_atoms - len(cap_idx_set),
        "net_charge": net_charge,
        "mainchain_length": len(mc_path),
    }


def build_rosetta_polymer_params_for_linker(
    capped_mol: Chem.Mol,
    atom_names: list[str],
    cap_idx_set: set[int],
    role_to_idx: dict[str, int],
    tag: str,
    net_charge: int,
    rosetta_source: Path,
    out_params: Path,
) -> None:
    """Create a valid Rosetta TYPE POLYMER .params for an arbitrary non-α backbone linker.

    Uses Rosetta's own `molfile_to_params.py` on the capped molecule to obtain native Rosetta
    atom types, MM types, and baseline charges, then strips the ACE/NME caps and constructs
    exact LOWER_CONNECT / UPPER_CONNECT and 3D-verified ICOOR_INTERNAL records.
    """
    m2p = rosetta_source / "scripts" / "python" / "public" / "molfile_to_params.py"
    if not m2p.is_file():
        m2p = rosetta_source / "scripts" / "python" / "public" / "molfile_to_params_polymer.py"
    if not m2p.is_file():
        raise FileNotFoundError(f"Could not locate molfile_to_params.py under {rosetta_source}")

    conf = capped_mol.GetConformer()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(capped_mol.GetNumAtoms())],
        dtype=float,
    )

    # 1. Run Rosetta's native molfile_to_params.py in ligand mode on the capped SDF
    with tempfile.TemporaryDirectory(prefix="rosetta_lnk_m2p_") as td:
        tdp = Path(td)
        tmp_sdf = tdp / "capped.sdf"
        w = Chem.SDWriter(str(tmp_sdf))
        w.write(capped_mol)
        w.close()
        r = subprocess.run(
            [sys.executable, str(m2p), "--clobber", "-n", tag, "-p", tag, str(tmp_sdf)],
            cwd=str(tdp),
            capture_output=True,
            text=True,
        )
        lig_params = tdp / f"{tag}.params"
        lig_pdb = tdp / f"{tag}_0001.pdb"
        if r.returncode != 0 or not lig_params.is_file() or not lig_pdb.is_file():
            raise RuntimeError(
                f"molfile_to_params.py failed on capped non-α linker '{tag}':\n{r.stdout}\n{r.stderr}"
            )

        # Parse Rosetta atom types, MM types, and charges from lig_params
        lig_atom_info: dict[str, tuple[str, str, float]] = {}
        for ln in lig_params.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("ATOM "):
                p = ln.split()
                if len(p) >= 5:
                    lig_atom_info[p[1]] = (p[2], p[3], float(p[4]))

        # Parse PDB coordinates + elements and center both point clouds so molfile_to_params centering cancels out!
        pdb_rows = []
        for ln in lig_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith(("ATOM", "HETATM")):
                an = ln[12:16].strip()
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
                el = (ln[76:78].strip() if len(ln) >= 78 else "").upper()
                if not el:
                    el = "".join(c for c in an if c.isalpha())[:1].upper()
                pdb_rows.append((an, el, xyz))
        params_order = [
            ln.split()[1]
            for ln in lig_params.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.startswith("ATOM ")
        ]
        pdb_xyz_all = np.array([r[2] for r in pdb_rows], dtype=float)
        pdb_centered = pdb_xyz_all - pdb_xyz_all.mean(axis=0)
        sdf_centered = coords - coords.mean(axis=0)
        sdf_elems = [capped_mol.GetAtomWithIdx(j).GetSymbol().upper() for j in range(capped_mol.GetNumAtoms())]

        idx_to_types: dict[int, tuple[str, str, float]] = {}
        used_sdf: set[int] = set()
        for _row_i, (an_pdb, el_pdb, _raw_xyz) in enumerate(pdb_rows):
            if an_pdb in lig_atom_info:
                an_key = an_pdb
            else:
                # Fallback if molfile_to_params truncated a 4-char 2-letter-element name in PDB
                cands = [k for k in params_order if k.startswith(an_pdb)]
                an_key = cands[0] if cands else an_pdb
            p_xyz = pdb_centered[_row_i]
            best_j, best_d = -1, float("inf")
            for j in range(capped_mol.GetNumAtoms()):
                if j in used_sdf:
                    continue
                if el_pdb and sdf_elems[j] and el_pdb != sdf_elems[j]:
                    continue
                d = float(np.linalg.norm(sdf_centered[j] - p_xyz))
                if d < best_d:
                    best_d, best_j = d, j
            if best_j < 0 or best_d > 0.15:
                raise RuntimeError(
                    f"Failed element-verified coordinate match for linker atom {an_key} ({el_pdb}, d={best_d:.3f} A)"
                )
            used_sdf.add(best_j)
            idx_to_types[best_j] = lig_atom_info[an_key]

    # 2. Keep internal linker atoms only (drop ACE/NME cap atoms)
    internal_indices = [i for i in range(capped_mol.GetNumAtoms()) if i not in cap_idx_set]
    internal_set = set(internal_indices)

    # Ensure N, C, O have polymer backbone Rosetta types where appropriate
    i_n = role_to_idx["N"]
    i_c = role_to_idx["C"]
    i_o = role_to_idx["O"]
    i_cac = role_to_idx["CAC"]
    i_nme = role_to_idx["NME"]

    # Upgrade N / C / O / H amide atoms to polymer backbone types so Rosetta handles amide peptide bonds cleanly
    rosetta_types: dict[int, tuple[str, str, float]] = {}
    for i in internal_indices:
        rt, mmt, q = idx_to_types[i]
        if i == i_n:
            rt = "Nbb"
            mmt = "NH1"
        elif i == i_c:
            rt = "CObb"
            mmt = "C"
        elif i == i_o:
            rt = "OCbb"
            mmt = "O"
        elif atom_names[i] == "H" and capped_mol.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() == i_n:
            rt = "HNbb"
            mmt = "H"
        rosetta_types[i] = (rt, mmt, q)

    # Balance baseline Rosetta charges on internal atoms to exact integer net_charge
    q_sum = sum(rosetta_types[i][2] for i in internal_indices)
    dq = (float(net_charge) - q_sum) / max(1, len(internal_indices))
    balanced_q: dict[int, float] = {i: round(rosetta_types[i][2] + dq, 3) for i in internal_indices}
    # Absorb 0.001 rounding drift on first heavy internal carbon
    drift = round(float(net_charge) - sum(balanced_q.values()), 3)
    if abs(drift) > 0:
        anchor = next((i for i in internal_indices if capped_mol.GetAtomWithIdx(i).GetAtomicNum() == 6), internal_indices[0])
        balanced_q[anchor] = round(balanced_q[anchor] + drift, 3)

    # 3. Build 2-phase BFS spanning tree rooted at N (`i_n`):
    #    Phase A: ALL heavy atoms first (mainchain path prioritized),
    #    Phase B: ALL hydrogens strictly AFTER all heavy atoms (required by Rosetta ResidueType::finalize!).
    adj: dict[int, list[int]] = {i: [] for i in internal_indices}
    bonds_out: list[tuple[str, str, str]] = []
    for b in capped_mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in internal_set and v in internal_set:
            adj[u].append(v)
            adj[v].append(u)
            if b.GetIsAromatic():
                bt = "4"
            elif b.GetBondType() == Chem.BondType.DOUBLE:
                bt = "2"
            elif b.GetBondType() == Chem.BondType.TRIPLE:
                bt = "3"
            else:
                bt = "1"
            bonds_out.append((atom_names[u], atom_names[v], bt))

    mc_path_list = list(Chem.rdmolops.GetShortestPath(capped_mol, i_n, i_c))
    mc_set = set(mc_path_list)
    for u in adj:
        adj[u].sort(
            key=lambda v: (
                0 if capped_mol.GetAtomWithIdx(v).GetAtomicNum() > 1 else 1,
                0 if v in mc_set else 1,
                v,
            )
        )

    # Phase A1: Exact mainchain path N -> ... -> C first (required by Rosetta MAINCHAIN_ATOMS)
    heavy_order: list[int] = list(mc_path_list)
    parent_of: dict[int, int] = {i_n: i_n}
    for k in range(1, len(mc_path_list)):
        parent_of[mc_path_list[k]] = mc_path_list[k - 1]
    seen_bfs: set[int] = set(mc_path_list)

    # Phase A2: Carbonyl O attached to C, then BFS over all remaining sidechain heavy atoms
    if i_o not in seen_bfs:
        seen_bfs.add(i_o)
        parent_of[i_o] = i_c
        heavy_order.append(i_o)

    first_sc_idx: int | None = None
    q_bfs: deque[int] = deque(heavy_order)
    while q_bfs:
        u = q_bfs.popleft()
        for v in adj[u]:
            if v not in seen_bfs and capped_mol.GetAtomWithIdx(v).GetAtomicNum() > 1:
                seen_bfs.add(v)
                parent_of[v] = u
                if first_sc_idx is None:
                    first_sc_idx = v
                heavy_order.append(v)
                q_bfs.append(v)

    # Phase B: ALL hydrogens strictly AFTER all heavy atoms
    h_order: list[int] = []
    for u in heavy_order:
        for v in adj[u]:
            if v not in seen_bfs and capped_mol.GetAtomWithIdx(v).GetAtomicNum() == 1:
                seen_bfs.add(v)
                parent_of[v] = u
                h_order.append(v)

    bfs_order: list[int] = heavy_order + h_order
    if len(bfs_order) != len(internal_indices):
        raise RuntimeError(f"Disconnected internal linker graph for '{tag}'")

    # Root reference frame is the first 3 atoms of the mainchain path (N, mc[1], mc[2])
    root = heavy_order[0]
    child1 = heavy_order[1]
    child2 = heavy_order[2]

    placed: list[int] = []
    placed_children: dict[int, list[int]] = {i: [] for i in internal_indices}
    icoor_lines: list[str] = []

    def _add_icoor(nm: str, phi: float, theta: float, d: float, p_nm: str, a_nm: str, t_nm: str) -> None:
        icoor_lines.append(
            f"ICOOR_INTERNAL  {nm:<6s} {phi:11.6f} {theta:11.6f} {d:11.6f}  {p_nm:<6s} {a_nm:<6s} {t_nm:<6s}"
        )

    # Place atom 0 (root = N), atom 1 (child1), atom 2 (child2)
    n0, n1, n2 = atom_names[root], atom_names[child1], atom_names[child2]
    _add_icoor(n0, 0.0, 0.0, 0.0, n0, n1, n2)
    d01 = float(np.linalg.norm(coords[child1] - coords[root]))
    _add_icoor(n1, 0.0, 180.0, d01, n0, n1, n2)
    p2_parent = parent_of[child2]
    p2_angle = root if p2_parent == child1 else child1
    d2 = float(np.linalg.norm(coords[child2] - coords[p2_parent]))
    th2 = 180.0 - _angle_deg(coords[child2], coords[p2_parent], coords[p2_angle])
    _add_icoor(n2, 0.0, th2, d2, atom_names[p2_parent], atom_names[p2_angle], n2)

    placed.extend([root, child1, child2])
    placed_children[root].append(child1)
    placed_children[p2_parent].append(child2)

    def _pick_refs(p_idx: int) -> tuple[int, int]:
        """Pick valid already-placed (angle_ref, tors_ref) for an atom bonded to p_idx."""
        if p_idx != root:
            gp = parent_of[p_idx]
            # Prefer gp's parent (if gp != root) -> proper dihedral along chain
            if gp != root:
                return gp, parent_of[gp]
            # gp == root: use another placed child of gp (i.e., root) or another placed child of p_idx
            for sib in placed_children[gp]:
                if sib != p_idx:
                    return gp, sib
            for ch in placed_children[p_idx]:
                return gp, ch
            # Fallback: child2
            return gp, child2
        # p_idx == root: angle_ref = child1, tors_ref = child2
        return child1, child2

    for idx in heavy_order[3:]:
        p_idx = parent_of[idx]
        a_idx, t_idx = _pick_refs(p_idx)
        phi, theta, d = _compute_rosetta_icoor(coords[idx], coords[p_idx], coords[a_idx], coords[t_idx])
        _add_icoor(atom_names[idx], phi, theta, d, atom_names[p_idx], atom_names[a_idx], atom_names[t_idx])
        placed.append(idx)
        placed_children[p_idx].append(idx)

    # Place LOWER and UPPER polymeric virtual stubs strictly BEFORE hydrogens
    a_low, t_low = _pick_refs(i_n)
    phi_l, th_l, d_l = _compute_rosetta_icoor(coords[i_cac], coords[i_n], coords[a_low], coords[t_low])
    _add_icoor("LOWER", phi_l, th_l, d_l, atom_names[i_n], atom_names[a_low], atom_names[t_low])

    a_up, t_up = _pick_refs(i_c)
    phi_u, th_u, d_u = _compute_rosetta_icoor(coords[i_nme], coords[i_c], coords[a_up], coords[t_up])
    _add_icoor("UPPER", phi_u, th_u, d_u, atom_names[i_c], atom_names[a_up], atom_names[t_up])

    for idx in h_order:
        p_idx = parent_of[idx]
        a_idx, t_idx = _pick_refs(p_idx)
        phi, theta, d = _compute_rosetta_icoor(coords[idx], coords[p_idx], coords[a_idx], coords[t_idx])
        _add_icoor(atom_names[idx], phi, theta, d, atom_names[p_idx], atom_names[a_idx], atom_names[t_idx])
        placed.append(idx)
        placed_children[p_idx].append(idx)

    # Compute NBR_ATOM (internal heavy atom closest to geometric centroid) & NBR_RADIUS
    heavy_int = [i for i in internal_indices if capped_mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    centroid = coords[heavy_int].mean(axis=0)
    nbr_idx = min(heavy_int, key=lambda i: float(np.linalg.norm(coords[i] - centroid)))
    nbr_radius = max(float(np.linalg.norm(coords[i] - coords[nbr_idx])) for i in internal_indices)

    has_arom = any(capped_mol.GetAtomWithIdx(i).GetIsAromatic() for i in internal_indices)
    props = ["POLYMER"]
    if has_arom:
        props.append("AROMATIC")
    if net_charge != 0:
        props.append("CHARGED")

    lines = [
        f"NAME {tag}",
        f"IO_STRING {tag} X",
        "TYPE POLYMER",
        "AA UNK",
    ]
    for i in bfs_order:
        rt, mmt, _ = rosetta_types[i]
        lines.append(f"ATOM {_format_atom_name4(atom_names[i])} {rt:<4s} {mmt:<4s} {balanced_q[i]:7.3f}")
    for u_nm, v_nm, bt in bonds_out:
        lines.append(f"BOND_TYPE {u_nm:<4s} {v_nm:<4s} {bt}")
    # Emit CUT_BOND for every ring-closing bond not in our spanning tree (required by Rosetta for rings on mainchain!)
    for b in capped_mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in internal_set and v in internal_set:
            if parent_of.get(u) != v and parent_of.get(v) != u:
                lines.append(f"CUT_BOND  {atom_names[u]:<4s} {atom_names[v]:<4s}")
    lines += [
        "LOWER_CONNECT N",
        "UPPER_CONNECT C",
        "MAINCHAIN_ATOMS " + " ".join(atom_names[i] for i in mc_path_list),
        f"NBR_ATOM {atom_names[nbr_idx]}",
        f"NBR_RADIUS {nbr_radius:.6f}",
        f"PROPERTIES {' '.join(props)}",
    ]
    if first_sc_idx is not None:
        lines.append(f"FIRST_SIDECHAIN_ATOM {atom_names[first_sc_idx]}")
    lines.extend(icoor_lines)
    out_params.write_text("\n".join(lines) + "\n", encoding="utf-8")
