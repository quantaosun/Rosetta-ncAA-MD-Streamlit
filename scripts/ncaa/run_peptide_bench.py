#!/usr/bin/env python3
"""
Standalone PyRosetta Linear & Head-to-Tail Cyclic Peptide Test Bench.

Runs in an isolated child process so Streamlit (or any caller) can evaluate
different ncAA `.params` files cleanly without PyRosetta's global
`pyrosetta.init()` state colliding across runs, and stages files into a
space-free directory so `-extra_res_fa` works even when the repository path
contains spaces.

Supports:
  - Arbitrary 3-character ncAA residue tags (single or multiple insertions)
  - Linear peptides and head-to-tail cyclic macrocycles
  - Random-start FastRelax (ref2015) sampling + Kabsch CA-RMSD greedy clustering
  - Weighted ref2015 energy breakdown + per-residue energy totals
  - PDB round-trip verification, 3D CORN chirality check, and ResidueType inspection
  - Optional AmberTools `tleap` + OpenMM GBn2 minimization / short MD stability check
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import preflight  # noqa: E402

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_SET = set(AA3_TO_1.values())


def parse_sequence_spec(spec: str, ncaa_tag: str, ncaa_index: int | None = None) -> tuple[str, list[int]]:
    """
    Parse either:
      - Dash/comma/space-separated 3-letter tokens, e.g. 'ALA-ALA-X01-ALA-ALA'
      - Compact 1-letter canonical template + 1-based ncaa_index, e.g. 'AAAAA' with ncaa_index=3
      - Compact 1-letter string with 'X' placeholder(s), e.g. 'AAXAA'
    Returns (canonical_1letter_template, list_of_1based_ncaa_positions).
    """
    raw = spec.strip().upper()
    if raw.startswith("CYCLO(") and raw.endswith(")"):
        raw = raw[6:-1].strip()
    if not raw:
        raise ValueError("Sequence cannot be empty.")

    tag = ncaa_tag.strip().upper()
    if any(sep in raw for sep in ("-", ",", " ")):
        tokens = [t for t in re.split(r"[-,\s]+", raw) if t]
        letters: list[str] = []
        positions: list[int] = []
        for idx, tok in enumerate(tokens, start=1):
            if tok == tag or tok in ("X", "NCAA"):
                letters.append("A")
                positions.append(idx)
            elif tok in AA3_TO_1:
                letters.append(AA3_TO_1[tok])
            elif len(tok) == 1 and tok in AA1_SET:
                letters.append(tok)
            else:
                raise ValueError(
                    f"Unrecognized residue token '{tok}' (expected canonical 3-letter/1-letter AA or '{tag}')."
                )
        if not positions and ncaa_index is not None:
            if not (1 <= ncaa_index <= len(letters)):
                raise ValueError(f"ncaa_index {ncaa_index} out of range 1..{len(letters)}")
            positions = [ncaa_index]
        return "".join(letters), positions

    # Compact 1-letter sequence (e.g., AAAAA or AAXAA)
    letters = []
    positions = []
    for idx, ch in enumerate(raw, start=1):
        if ch == "X":
            letters.append("A")
            positions.append(idx)
        elif ch in AA1_SET:
            letters.append(ch)
        else:
            raise ValueError(f"Unsupported 1-letter amino acid '{ch}' in '{raw}'.")
    if not positions:
        pos = ncaa_index if ncaa_index is not None else max(1, (len(letters) + 1) // 2)
        if not (1 <= pos <= len(letters)):
            raise ValueError(f"ncaa_index {pos} out of range 1..{len(letters)}")
        positions = [pos]
    return "".join(letters), positions


ROSETTA_D_AAS = {
    "DALA", "DARG", "DASN", "DASP", "DCYS", "DGLN", "DGLU", "DHIS", "DILE",
    "DLEU", "DLYS", "DMET", "DPHE", "DPRO", "DSER", "DTHR", "DTRP", "DTYR", "DVAL",
}

# Rosetta 3-letter PDB residue codes for built-in D-amino acids -> AMBER ff14SB canonical template
# (ff14SB is mirror-symmetric; tleap preserves the exact 3D D-chirality coordinates from the PDB).
ROSETTA_D_PDB3_TO_AMBER = {
    "DAL": "ALA", "DAR": "ARG", "DAN": "ASN", "DAS": "ASP", "DCY": "CYS",
    "DGN": "GLN", "DGL": "GLU", "DHI": "HIE", "DIL": "ILE", "DLE": "LEU",
    "DLY": "LYS", "DME": "MET", "DPH": "PHE", "DPR": "PRO", "DSE": "SER",
    "DTH": "THR", "DTR": "TRP", "DTY": "TYR", "DVA": "VAL",
}
ROSETTA_D_PDB3_TO_FULL = {
    "DAL": "DALA", "DAR": "DARG", "DAN": "DASN", "DAS": "DASP", "DCY": "DCYS",
    "DGN": "DGLN", "DGL": "DGLU", "DHI": "DHIS", "DIL": "DILE", "DLE": "DLEU",
    "DLY": "DLYS", "DME": "DMET", "DPH": "DPHE", "DPR": "DPRO", "DSE": "DSER",
    "DTH": "DTHR", "DTR": "DTRP", "DTY": "DTYR", "DVA": "DVAL",
}


def parse_multi_ncaa_sequence(
    seq_str: str,
    ncaa_tags: set[str],
    primary_tag: str | None = None,
    ncaa_index: int | None = None,
) -> tuple[str, list[tuple[int, str]]]:
    """Parse a linear/cyclic sequence containing 0, 1, or N distinct ncAA tags (and built-in D-AAs).

    Returns (template_1letter_for_pose_from_sequence, [(1_based_pos, mutate_to_resname), ...]).
    """
    tags_up = {t.strip().upper() for t in ncaa_tags if t and t.strip()}
    if primary_tag:
        tags_up.add(primary_tag.strip().upper())
    raw = seq_str.strip()
    if raw.lower().startswith("cyclo(") and raw.endswith(")"):
        raw = raw[6:-1].strip()
    raw_up = raw.upper()

    if any(sep in raw_up for sep in ("-", " ", ",", "_")):
        tokens = [t for t in re.split(r"[\-\s,_]+", raw_up) if t]
        letters: list[str] = []
        mutations: list[tuple[int, str]] = []
        for idx, tok in enumerate(tokens, start=1):
            if tok in tags_up:
                letters.append("A")
                mutations.append((idx, tok))
            elif tok == "X" and primary_tag:
                letters.append("A")
                mutations.append((idx, primary_tag.strip().upper()))
            elif tok in ROSETTA_D_AAS:
                letters.append("A")
                mutations.append((idx, tok))
            elif tok in ROSETTA_D_PDB3_TO_FULL:
                letters.append("A")
                mutations.append((idx, ROSETTA_D_PDB3_TO_FULL[tok]))
            elif tok in AA3_TO_1:
                letters.append(AA3_TO_1[tok])
            elif len(tok) == 1 and tok in AA1_SET:
                letters.append(tok)
            elif tok.startswith("BLK"):
                raise ValueError(
                    f"Sequence contains synthetic covalent-crosslink placeholder '{tok}' "
                    "(from a non-standard bridge such as a triazole/lactam/disulfide linker). "
                    "Remove 'BLK*' tokens to build the α-peptide core (or replace disulfide 'BLK*' with 'CYS')."
                )
            else:
                raise ValueError(
                    f"Unrecognized residue token '{tok}' (expected canonical AA, built-in D-AA, or loaded ncAA {sorted(tags_up)})."
                )
        if not mutations and ncaa_index is not None and primary_tag:
            if not (1 <= ncaa_index <= len(letters)):
                raise ValueError(f"ncaa_index {ncaa_index} out of range 1..{len(letters)}")
            mutations = [(ncaa_index, primary_tag.strip().upper())]
        return "".join(letters), mutations

    # Fallback to single-tag compact 1-letter parser
    tmpl, pos_list = parse_sequence_spec(seq_str, primary_tag or next(iter(tags_up), "X01"), ncaa_index)
    ptag = (primary_tag or next(iter(tags_up), "X01")).strip().upper()
    return tmpl, [(p, ptag) for p in pos_list]


def _stage_params_and_sidecars(
    params_path: Path,
    stage_dir: Path,
    rotamers_path: Path | None = None,
    prepin_path: Path | None = None,
    frcmod_path: Path | None = None,
    gaff2_frcmod_path: Path | None = None,
) -> dict[str, Path | None]:
    """Copy params and any referenced PDB_ROTAMERS / AMBER files into a space-free dir."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_params = stage_dir / params_path.name
    shutil.copy2(params_path, staged_params)

    # Check if the .params file references a PDB_ROTAMERS file.
    params_text = staged_params.read_text(errors="replace")
    rot_ref = None
    for line in params_text.splitlines():
        s = line.strip()
        if s.startswith("PDB_ROTAMERS "):
            rot_ref = s.split(None, 1)[1].strip()
            break

    staged_rotamers = None
    if rotamers_path is not None and rotamers_path.is_file():
        target_name = Path(rot_ref).name if rot_ref else rotamers_path.name
        staged_rotamers = stage_dir / target_name
        shutil.copy2(rotamers_path, staged_rotamers)
    elif rot_ref:
        cand = params_path.parent / rot_ref
        if not cand.is_file():
            cand = params_path.parent / Path(rot_ref).name
        if cand.is_file():
            staged_rotamers = stage_dir / Path(rot_ref).name
            shutil.copy2(cand, staged_rotamers)
            if rot_ref != staged_rotamers.name:
                new_lines = [
                    f"PDB_ROTAMERS {staged_rotamers.name}" if ln.strip().startswith("PDB_ROTAMERS ") else ln
                    for ln in params_text.splitlines()
                ]
                staged_params.write_text("\n".join(new_lines) + "\n")

    staged_prepin = None
    if prepin_path is not None and prepin_path.is_file():
        staged_prepin = stage_dir / prepin_path.name
        shutil.copy2(prepin_path, staged_prepin)

    staged_frcmod = None
    if frcmod_path is not None and frcmod_path.is_file():
        staged_frcmod = stage_dir / frcmod_path.name
        shutil.copy2(frcmod_path, staged_frcmod)

    staged_gaff2 = None
    if gaff2_frcmod_path is not None and gaff2_frcmod_path.is_file():
        staged_gaff2 = stage_dir / gaff2_frcmod_path.name
        shutil.copy2(gaff2_frcmod_path, staged_gaff2)
    elif frcmod_path is not None and frcmod_path.name.endswith("_amber.frcmod"):
        sib = frcmod_path.with_name(frcmod_path.name.replace("_amber.frcmod", "_gaff2.frcmod"))
        if sib.is_file():
            staged_gaff2 = stage_dir / sib.name
            shutil.copy2(sib, staged_gaff2)

    return {
        "params": staged_params,
        "rotamers": staged_rotamers,
        "prepin": staged_prepin,
        "frcmod": staged_frcmod,
        "gaff2_frcmod": staged_gaff2,
    }


def _ca_array(pose) -> np.ndarray:
    pts = []
    for i in range(1, pose.total_residue() + 1):
        rsd = pose.residue(i)
        v = rsd.xyz("CA") if rsd.has("CA") else rsd.xyz(rsd.nbr_atom())
        pts.append([v.x, v.y, v.z])
    return np.array(pts, dtype=float)


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean(0)
    b0 = b - b.mean(0)
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a0 - b0 @ r.T) ** 2).sum(1).mean()))


def _angle_deg_np(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    u = a - b
    v = c - b
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom < 1e-9:
        return 0.0
    return float(math.degrees(math.acos(np.clip(float(np.dot(u, v)) / denom, -1.0, 1.0))))


def _dihedral_deg_np(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-9:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def _measure_cyclic_closure(pose) -> dict:
    """Measure exact head-to-tail amide closure geometry: C(N)-N(1) bond, angles, and omega.

    Works for both α-amino acids and non-α backbone linkers (uses heavy neighbor of C/N when CA is absent).
    """
    n = pose.total_residue()

    def _pt(r: int, a: str) -> np.ndarray:
        v = pose.residue(r).xyz(a)
        return np.array([float(v.x), float(v.y), float(v.z)], dtype=float)

    def _heavy_nbr(r: int, anchor: str, exclude: str) -> np.ndarray:
        rsd = pose.residue(r)
        if rsd.has("CA"):
            return _pt(r, "CA")
        ai = rsd.atom_index(anchor)
        for ni in rsd.bonded_neighbor(ai):
            nm = rsd.atom_name(ni).strip()
            if nm != exclude and not rsd.type().atom_is_hydrogen(ni):
                v = rsd.xyz(ni)
                return np.array([float(v.x), float(v.y), float(v.z)], dtype=float)
        v = rsd.xyz(rsd.nbr_atom())
        return np.array([float(v.x), float(v.y), float(v.z)], dtype=float)

    ca_n, c_n = _heavy_nbr(n, "C", "O"), _pt(n, "C")
    n_1, ca_1 = _pt(1, "N"), _heavy_nbr(1, "N", "H")
    dist = float(np.linalg.norm(c_n - n_1))
    ang_ca_c_n = _angle_deg_np(ca_n, c_n, n_1)
    ang_c_n_ca = _angle_deg_np(c_n, n_1, ca_1)
    omega = _dihedral_deg_np(ca_n, c_n, n_1, ca_1)
    if abs(abs(omega) - 180.0) <= 25.0:
        isomer = "trans"
    elif abs(omega) <= 25.0:
        isomer = "cis"
    else:
        isomer = "twisted"
    closed_ok = (1.24 <= dist <= 1.45) and (104.0 <= ang_ca_c_n <= 128.0) and (109.0 <= ang_c_n_ca <= 134.0)
    return {
        "c_n_dist_A": round(dist, 3),
        "ca_c_n_deg": round(ang_ca_c_n, 1),
        "c_n_ca_deg": round(ang_c_n_ca, 1),
        "closure_omega_deg": round(omega, 1),
        "closure_isomer": isomer,
        "ring_closed_ok": closed_ok,
    }


def inject_cyclic_conect(pdb_path: Path, peptide_chain: str | None = None) -> None:
    """Append explicit PDB CONECT records for the head-to-tail C(last)-N(first) bond."""
    if not pdb_path.is_file():
        return
    lines = pdb_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Identify first and last residue serials on the target peptide chain
    res_atoms: list[tuple[tuple[str, str], dict[str, int]]] = []
    cur_key = None
    for ln in lines:
        if not ln.startswith(("ATOM  ", "HETATM")):
            continue
        ch = (ln[21:22].strip() or "A").upper()
        if peptide_chain is not None and ch != peptide_chain.upper():
            continue
        rkey = (ch, ln[22:27].strip())
        aname = ln[12:16].strip()
        try:
            serial = int(ln[6:11].strip())
        except ValueError:
            continue
        if rkey != cur_key:
            res_atoms.append((rkey, {}))
            cur_key = rkey
        res_atoms[-1][1][aname] = serial

    if len(res_atoms) < 3:
        return
    n_first = res_atoms[0][1].get("N")
    c_last = res_atoms[-1][1].get("C")
    if not n_first or not c_last:
        return

    conect1 = f"CONECT{c_last:5d}{n_first:5d}"
    conect2 = f"CONECT{n_first:5d}{c_last:5d}"
    if conect1 in lines:
        return

    # Insert right before END (or append at bottom)
    out = []
    inserted = False
    for ln in lines:
        if ln.strip() == "END" and not inserted:
            out.append(conect1)
            out.append(conect2)
            inserted = True
        out.append(ln)
    if not inserted:
        out.append(conect1)
        out.append(conect2)
        out.append("END")
    pdb_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _inspect_ncaa_residue(pose, res_idx: int) -> dict:
    rsd = pose.residue(res_idx)
    rt = rsd.type()

    def _xyz(aname: str):
        if rsd.has(aname):
            v = rsd.xyz(aname)
            return (float(v.x), float(v.y), float(v.z))
        return None

    # Locate first non-backbone heavy atom bonded to CA for 3D CORN chirality check.
    n_pt = _xyz("N")
    ca_pt = _xyz("CA")
    c_pt = _xyz("C")
    ha_pt = _xyz("HA") or _xyz("1HA")
    r_pt = None
    if rsd.has("CA"):
        ca_idx = rsd.atom_index("CA")
        for nbr_idx in rsd.bonded_neighbor(ca_idx):
            nm = rsd.atom_name(nbr_idx).strip()
            if nm not in ("N", "C") and not rt.atom_is_hydrogen(nbr_idx):
                v = rsd.xyz(nbr_idx)
                r_pt = (float(v.x), float(v.y), float(v.z))
                break

    chir_3d = None
    n_ca_c = None
    if n_pt and ca_pt and c_pt:
        n_ca_c = round(preflight.bond_angle_deg(n_pt, ca_pt, c_pt), 2)
        if r_pt:
            chir_3d = preflight.classify_3d_alpha_chirality(n_pt, ca_pt, c_pt, r_pt, ha_pt)

    charge_sum = sum(float(rt.atom_charge(i)) for i in range(1, rt.natoms() + 1))
    return {
        "pose_index": res_idx,
        "name3": rsd.name3().strip(),
        "full_name": rt.name(),
        "natoms": int(rt.natoms()),
        "nchi": int(rsd.nchi()),
        "is_aromatic": bool(rt.is_aromatic()),
        "is_l_aa": bool(rt.is_l_aa()),
        "is_d_aa": bool(rt.is_d_aa()),
        "charge_sum": round(charge_sum, 4),
        "angle_N_CA_C": n_ca_c,
        "chirality_3d": chir_3d,
    }


def _amber_atom_name(name: str) -> str:
    if name and name[0] in "123" and len(name) > 1 and name[1].isalpha():
        return name[1:] + name[0]
    return name


def _parse_prepin_atom_names(prepin_path: Path) -> set[str]:
    names: set[str] = set()
    for line in prepin_path.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) >= 10 and p[0].isdigit() and not p[1].upper().startswith("DUMM"):
            names.add(p[1].strip())
    return names


def _is_pdb_hydrogen(atom_name: str, element_col: str) -> bool:
    el = element_col.strip().upper()
    if el == "H":
        return True
    an = atom_name.strip().upper()
    if not el and an and (an[0] == "H" or (an[0].isdigit() and len(an) > 1 and an[1] == "H")):
        return True
    return False


def _run_amber_openmm_check(
    best_pdb: Path,
    prepin: Path,
    frcmod: Path,
    mode: str,
    n_res: int,
    stage_dir: Path,
    md_ps: float = 0.0,
    gaff2_frcmod: Path | None = None,
) -> dict:
    """Optional AmberTools tleap + OpenMM GBn2 energy minimization / short MD check."""
    tleap = shutil.which("tleap") or str(Path(sys.executable).with_name("tleap"))
    if not Path(tleap).is_file():
        return {"ran": False, "error": "tleap executable not found in PATH"}

    prepin_atoms = _parse_prepin_atom_names(prepin)
    amber_pdb = stage_dir / "peptide_amber.pdb"
    out_lines = []
    for line in best_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            raw_aname = line[12:16].strip()
            resname = line[17:20].strip().upper()
            elem = line[76:78] if len(line) >= 78 else ""
            if resname in AA3_TO_1 or resname in ROSETTA_D_PDB3_TO_AMBER:
                # Strip canonical L/D hydrogens so tleap rebuilds exact ff14SB names
                # (preserving exact 3D D-chirality heavy-atom coordinates for D-AAs).
                if _is_pdb_hydrogen(raw_aname, elem):
                    continue
                if mode == "cyclic" and raw_aname == "OXT":
                    continue
                if resname in ROSETTA_D_PDB3_TO_AMBER:
                    line = line[:17] + f"{ROSETTA_D_PDB3_TO_AMBER[resname]:<3s}" + line[20:]
                elif resname == "HIS":
                    line = line[:17] + "HIE" + line[20:]
                out_lines.append("ATOM  " + line[6:])
            else:
                # ncAA residue: preserve all atoms (heavy + H) and match exact prepin atom names.
                if raw_aname in prepin_atoms:
                    new_nm = raw_aname
                else:
                    cand = _amber_atom_name(raw_aname)
                    new_nm = cand if cand in prepin_atoms else cand
                an_field = new_nm if len(new_nm) == 4 else f" {new_nm:<3s}"
                line = line[:12] + an_field[:4] + line[16:]
                out_lines.append(line)
        elif line.startswith(("TER", "END")):
            out_lines.append(line)
    amber_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    # In head-to-tail cyclic mode, clear default N-term/C-term residue mapping (NALA/CALA)
    # so residue 1 and residue N use internal backbone templates and bond cleanly via C(N)-N(1).
    cyclic_prep = "clearPdbResMap\n" if mode == "cyclic" else ""
    bond_cmd = f"bond pep.{n_res}.C pep.1.N\n" if mode == "cyclic" else ""
    gaff2_line = f"loadamberparams {gaff2_frcmod}\n" if (gaff2_frcmod and gaff2_frcmod.is_file()) else ""
    leap_in = stage_dir / "tleap_bench.in"
    prmtop_path = stage_dir / "pep.prmtop"
    inpcrd_path = stage_dir / "pep.inpcrd"
    leap_in.write_text(
        f"source leaprc.protein.ff14SB\n"
        f"source leaprc.gaff2\n"
        f"set default PBRadii mbondi3\n"
        f"{cyclic_prep}"
        f"loadamberprep {prepin}\n"
        f"{gaff2_line}"
        f"loadamberparams {frcmod}\n"
        f"pep = loadPdb {amber_pdb}\n"
        f"{bond_cmd}"
        f"check pep\n"
        f"saveAmberParm pep {prmtop_path} {inpcrd_path}\n"
        f"quit\n",
        encoding="utf-8",
    )
    res = subprocess.run([tleap, "-f", str(leap_in)], cwd=stage_dir, capture_output=True, text=True)
    log_text = (res.stdout or "") + (res.stderr or "")
    (stage_dir / "tleap_bench.log").write_text(log_text, encoding="utf-8")
    m_exit = re.search(r"Exiting LEaP:\s*Errors\s*=\s*(\d+);\s*Warnings\s*=\s*(\d+)", log_text)
    leap_errs = int(m_exit.group(1)) if m_exit else (0 if res.returncode == 0 else 1)
    if res.returncode != 0 or leap_errs > 0 or not prmtop_path.is_file() or prmtop_path.stat().st_size == 0:
        return {
            "ran": True,
            "tleap_ok": False,
            "error": f"tleap failed to build prmtop/inpcrd (errors={leap_errs})",
            "tleap_tail": "\n".join(log_text.splitlines()[-25:]),
        }

    result: dict = {
        "ran": True,
        "tleap_ok": True,
        "prmtop_bytes": prmtop_path.stat().st_size,
        "tleap_tail": "\n".join(log_text.splitlines()[-12:]),
    }

    try:
        from openmm import LangevinIntegrator, Platform, unit
        from openmm.app import AmberInpcrdFile, AmberPrmtopFile, GBn2, HBonds, NoCutoff, PDBFile, Simulation
    except Exception as exc:
        result["openmm_ok"] = False
        result["openmm_note"] = f"OpenMM not importable: {exc}"
        return result

    try:
        prmtop = AmberPrmtopFile(str(prmtop_path))
        inpcrd = AmberInpcrdFile(str(inpcrd_path))
        system = prmtop.createSystem(
            nonbondedMethod=NoCutoff, constraints=HBonds, implicitSolvent=GBn2
        )
        integrator = LangevinIntegrator(
            300.0 * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtosecond
        )
        sim = Simulation(prmtop.topology, system, integrator, Platform.getPlatformByName("CPU"))
        sim.context.setPositions(inpcrd.positions)
        sim.minimizeEnergy(maxIterations=1000)
        e_min = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        result["openmm_ok"] = math.isfinite(e_min)
        result["minimized_kj_mol"] = round(float(e_min), 2)

        ca_idx = [
            next(a.index for a in res.atoms() if a.name == "CA")
            for res in prmtop.topology.residues()
        ]
        ref_ca = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)[ca_idx]

        rmsd_trace = []
        if md_ps > 0:
            sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin)
            total_steps = max(500, int(round(md_ps * 500.0)))  # 2 fs/step => 500 steps/ps
            n_chunks = min(20, max(1, total_steps // 500))
            chunk_steps = max(1, total_steps // n_chunks)
            for c in range(1, n_chunks + 1):
                sim.step(chunk_steps)
                st = sim.context.getState(getPositions=True, getEnergy=True)
                ca_now = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)[ca_idx]
                e_now = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                rmsd_trace.append({
                    "ps": round(c * chunk_steps * 0.002, 2),
                    "ca_rmsd_A": round(_kabsch_rmsd(ca_now, ref_ca), 3),
                    "energy_kj_mol": round(float(e_now), 2),
                })
            final_pdb = stage_dir / "md_final.pdb"
            with open(final_pdb, "w") as fh:
                PDBFile.writeFile(prmtop.topology, sim.context.getState(getPositions=True).getPositions(), fh)
            result["md_ps"] = round(n_chunks * chunk_steps * 0.002, 2)
            result["md_trace"] = rmsd_trace
            result["md_final_pdb"] = str(final_pdb)
            result["final_energy_kj_mol"] = rmsd_trace[-1]["energy_kj_mol"]
            result["mean_ca_rmsd_A"] = round(float(np.mean([r["ca_rmsd_A"] for r in rmsd_trace])), 3)
            result["max_ca_rmsd_A"] = round(float(np.max([r["ca_rmsd_A"] for r in rmsd_trace])), 3)
    except Exception as exc:
        result["openmm_ok"] = False
        result["openmm_error"] = str(exc)

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Run isolated PyRosetta linear/cyclic peptide benchmark.")
    ap.add_argument("--params", required=True, help="Path to primary ncAA .params file")
    ap.add_argument("--tag", required=True, help="Primary 3-char ncAA residue code (IO_STRING)")
    ap.add_argument("--rotamers", default=None, help="Optional primary PDB_ROTAMERS file path")
    ap.add_argument("--extra-params", action="append", default=[], help="Additional ncAA .params as TAG=PATH (repeatable for multi-ncAA peptides)")
    ap.add_argument("--extra-rotamers", action="append", default=[], help="Additional PDB_ROTAMERS as TAG=PATH (repeatable)")
    ap.add_argument("--prepin", default=None, help="Optional AMBER .prepin for tleap/OpenMM check")
    ap.add_argument("--frcmod", default=None, help="Optional AMBER _amber.frcmod for tleap/OpenMM check")
    ap.add_argument("--gaff2-frcmod", default=None, help="Optional GAFF2 _gaff2.frcmod for tleap/OpenMM check")
    ap.add_argument("--mode", choices=["linear", "cyclic"], default="linear")
    ap.add_argument("--sequence", default="AAAAA", help="Template sequence (1-letter or dash-separated 3-letter)")
    ap.add_argument("--ncaa-index", type=int, default=None, help="1-based index to mutate when using 1-letter template")
    ap.add_argument("--n-samples", type=int, default=10, help="Number of random-start FastRelax trajectories")
    ap.add_argument("--relax-repeats", type=int, default=2, help="FastRelax repeats per trajectory")
    ap.add_argument("--cluster-rmsd", type=float, default=2.0, help="CA-RMSD greedy clustering cutoff (Angstrom)")
    ap.add_argument("--closure-weight", type=float, default=5.0, help="Cyclic closure constraint weight (atom_pair/angle/dihedral)")
    ap.add_argument("--cyclic-init", choices=["compact_ring", "random"], default="compact_ring", help="Initial dihedral sampling strategy for cyclic closure")
    ap.add_argument("--allow-cis-omega", action="store_true", help="Allow cis-omega peptide bonds (helpful for tight 4-6 residue macrocycles)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-amber", action="store_true", help="Run tleap + OpenMM GBn2 minimization/MD check")
    ap.add_argument("--md-ps", type=float, default=0.0, help="Optional short OpenMM GBn2 MD duration in ps (0 = minimize only)")
    ap.add_argument("--out-dir", required=True, help="Output directory for bench_result.json and PDBs")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage into a space-free temporary directory so PyRosetta -extra_res_fa never splits on spaces.
    stage_dir = Path(tempfile.mkdtemp(prefix="ncaa_bench_"))
    try:
        staged = _stage_params_and_sidecars(
            Path(args.params).resolve(),
            stage_dir,
            Path(args.rotamers).resolve() if args.rotamers else None,
            Path(args.prepin).resolve() if args.prepin else None,
            Path(args.frcmod).resolve() if args.frcmod else None,
            Path(args.gaff2_frcmod).resolve() if args.gaff2_frcmod else None,
        )
        all_staged_params: list[Path] = [staged["params"]]
        all_ncaa_tags: set[str] = {args.tag.strip().upper()}
        extra_rot_map: dict[str, Path] = {}
        for item in args.extra_rotamers or []:
            if "=" in item:
                et, ep = item.split("=", 1)
                extra_rot_map[et.strip().upper()] = Path(ep.strip()).resolve()
        for item in args.extra_params or []:
            if "=" in item:
                et, ep = item.split("=", 1)
                et_up = et.strip().upper()
                ep_path = Path(ep.strip()).resolve()
            else:
                ep_path = Path(item.strip()).resolve()
                et_up = ep_path.stem.strip().upper()[:3]
            if ep_path.is_file():
                st_x = _stage_params_and_sidecars(ep_path, stage_dir, extra_rot_map.get(et_up))
                all_staged_params.append(st_x["params"])
                all_ncaa_tags.add(et_up)

        template_1l, ncaa_mutations = parse_multi_ncaa_sequence(
            args.sequence, all_ncaa_tags, primary_tag=args.tag, ncaa_index=args.ncaa_index
        )
        ncaa_positions = [pos for pos, _ in ncaa_mutations]
        if args.mode == "cyclic" and len(template_1l) < 4:
            raise ValueError("Head-to-tail cyclic peptides should have at least 4 residues.")

        import pyrosetta
        from pyrosetta.rosetta.core.chemical import ChemicalManager
        from pyrosetta.rosetta.core.conformation import ResidueFactory
        from pyrosetta.rosetta.core.kinematics import MoveMap
        from pyrosetta.rosetta.core.pose import (
            Pose,
            remove_lower_terminus_type_from_pose_residue,
            remove_upper_terminus_type_from_pose_residue,
        )
        from pyrosetta.rosetta.core.scoring import (
            ScoreType,
            name_from_score_type,
        )
        from pyrosetta.rosetta.protocols.cyclic_peptide import PeptideCyclizeMover
        from pyrosetta.rosetta.protocols.minimization_packing import MinMover
        from pyrosetta.rosetta.protocols.relax import FastRelax
        from pyrosetta.rosetta.protocols.simple_moves import DeclareBond, MutateResidue

        extra_res_str = " ".join(str(p) for p in all_staged_params)
        pyrosetta.init(extra_options=f"-mute all -extra_res_fa {extra_res_str}")

        rts = ChemicalManager.get_instance().residue_type_set("fa_standard")
        mut_by_pos = dict(ncaa_mutations)
        has_non_alpha = any(not rts.name_map(t).is_alpha_aa() for _, t in ncaa_mutations)

        if not has_non_alpha:
            base_pose = pyrosetta.pose_from_sequence(template_1l)
            for pos, mut_tag in ncaa_mutations:
                MutateResidue(pos, mut_tag).apply(base_pose)
        else:
            # Build polymer chain directly via append_residue_by_bond (works for α-AAs + D-AAs + non-α linkers!)
            aa1_to_3 = {v: k for k, v in AA3_TO_1.items()}
            seq_names = [
                mut_by_pos.get(pos, aa1_to_3[ch])
                for pos, ch in enumerate(template_1l, start=1)
            ]
            # For cyclic rings containing a non-α linker at pos 1 or N, rotate ring start so BOTH
            # cutpoint residues (pos 1 and pos N) are α-AAs (100% identical ring; satisfies Rosetta
            # PeptideCyclizeMover and pose_from_pdb check_good_cutpoint_neighbour!).
            if args.mode == "cyclic" and (
                not rts.name_map(seq_names[0]).is_alpha_aa()
                or not rts.name_map(seq_names[-1]).is_alpha_aa()
            ):
                n_len = len(seq_names)
                for shift in range(1, n_len):
                    rot_seq = seq_names[shift:] + seq_names[:shift]
                    if rts.name_map(rot_seq[0]).is_alpha_aa() and rts.name_map(rot_seq[-1]).is_alpha_aa():
                        seq_names = rot_seq
                        ncaa_positions = [
                            i for i, rn in enumerate(seq_names, start=1)
                            if rn in all_ncaa_tags or rn in ROSETTA_D_AAS
                        ]
                        break
            base_pose = Pose()
            for idx, rname in enumerate(seq_names, start=1):
                rt_cand = rts.name_map(rname)
                if idx == 1 and args.mode == "linear" and rt_cand.is_alpha_aa():
                    try:
                        rt_cand = rts.name_map(f"{rname}:NtermProteinFull")
                    except Exception:
                        pass
                elif idx == len(seq_names) and args.mode == "linear" and rt_cand.is_alpha_aa():
                    try:
                        rt_cand = rts.name_map(f"{rname}:CtermProteinFull")
                    except Exception:
                        pass
                rsd_obj = ResidueFactory.create_residue(rt_cand)
                if idx == 1:
                    base_pose.append_residue_by_jump(rsd_obj, 1)
                else:
                    base_pose.append_residue_by_bond(rsd_obj, True)

        def _apply_cyclic_closure_constraints(p):
            if p.residue(1).has("CA") and p.residue(p.total_residue()).has("CA"):
                PeptideCyclizeMover().apply(p)
                return
            # General head-to-tail amide closure constraints for non-α linkers at residue 1 or N
            from pyrosetta.rosetta.core.id import AtomID
            from pyrosetta.rosetta.core.scoring.constraints import (
                AngleConstraint,
                AtomPairConstraint,
                DihedralConstraint,
            )
            from pyrosetta.rosetta.core.scoring.func import CircularHarmonicFunc, HarmonicFunc

            nr = p.total_residue()
            rsd_n = p.residue(nr)
            rsd_1 = p.residue(1)
            c_idx = rsd_n.atom_index("C")
            n_idx = rsd_1.atom_index("N")

            def _heavy_nbr_idx(rsd, anchor_idx: int, excl: str) -> int:
                if rsd.has("CA"):
                    return rsd.atom_index("CA")
                for ni in rsd.bonded_neighbor(anchor_idx):
                    if rsd.atom_name(ni).strip() != excl and not rsd.type().atom_is_hydrogen(ni):
                        return ni
                return rsd.nbr_atom()

            c_prev_idx = _heavy_nbr_idx(rsd_n, c_idx, "O")
            n_next_idx = _heavy_nbr_idx(rsd_1, n_idx, "H")
            aid_c = AtomID(c_idx, nr)
            aid_cp = AtomID(c_prev_idx, nr)
            aid_n = AtomID(n_idx, 1)
            aid_nn = AtomID(n_next_idx, 1)

            p.add_constraint(AtomPairConstraint(aid_c, aid_n, HarmonicFunc(1.329, 0.02)))
            p.add_constraint(AngleConstraint(aid_cp, aid_c, aid_n, HarmonicFunc(math.radians(116.2), math.radians(2.5))))
            p.add_constraint(AngleConstraint(aid_c, aid_n, aid_nn, HarmonicFunc(math.radians(121.7), math.radians(2.5))))
            p.add_constraint(DihedralConstraint(aid_cp, aid_c, aid_n, aid_nn, CircularHarmonicFunc(math.pi, math.radians(5.0))))
            if rsd_n.has("O") and rsd_1.has("H"):
                aid_o = AtomID(rsd_n.atom_index("O"), nr)
                aid_h = AtomID(rsd_1.atom_index("H"), 1)
                p.add_constraint(DihedralConstraint(aid_o, aid_c, aid_n, aid_h, CircularHarmonicFunc(math.pi, math.radians(5.0))))

        n_res = base_pose.total_residue()
        scorefxn = pyrosetta.get_fa_scorefxn()
        relax_scorefxn = scorefxn.clone()
        pre_min_mover = None
        if args.mode == "cyclic":
            if base_pose.residue(1).is_lower_terminus():
                remove_lower_terminus_type_from_pose_residue(base_pose, 1)
            if base_pose.residue(n_res).is_upper_terminus():
                remove_upper_terminus_type_from_pose_residue(base_pose, n_res)
            db = DeclareBond()
            db.set(n_res, "C", 1, "N", False)
            db.apply(base_pose)
            _apply_cyclic_closure_constraints(base_pose)
            w_cyc = max(1.0, float(args.closure_weight))
            relax_scorefxn.set_weight(ScoreType.atom_pair_constraint, w_cyc)
            relax_scorefxn.set_weight(ScoreType.angle_constraint, w_cyc)
            relax_scorefxn.set_weight(ScoreType.dihedral_constraint, w_cyc)
            mm_pre = MoveMap()
            mm_pre.set_bb(True)
            mm_pre.set_chi(True)
            pre_min_mover = MinMover(mm_pre, relax_scorefxn, "lbfgs_armijo_nonmonotone", 0.01, True)

        initial_score = float(scorefxn(base_pose))
        relax = FastRelax(relax_scorefxn, max(1, int(args.relax_repeats)))
        rng = random.Random(args.seed)

        def randomize_torsions(p):
            for i in range(1, p.total_residue() + 1):
                if not p.residue(i).type().is_alpha_aa():
                    # Non-α backbone linker: preserve internal ring/linker geometry; let MinMover/FastRelax relax it
                    continue
                if args.mode == "cyclic" and args.cyclic_init == "compact_ring":
                    # Compact turn-like backbone basins fold into closed rings with far less strain
                    if i % 2 == 0:
                        p.set_phi(i, rng.uniform(-125.0, -45.0))
                        p.set_psi(i, rng.uniform(-55.0, 45.0))
                    else:
                        if p.residue(i).name3().strip() == "GLY":
                            p.set_phi(i, rng.uniform(45.0, 125.0))
                        else:
                            p.set_phi(i, rng.uniform(-145.0, -55.0))
                        p.set_psi(i, rng.uniform(-45.0, 155.0))
                else:
                    p.set_phi(i, rng.uniform(-180.0, 180.0))
                    p.set_psi(i, rng.uniform(-180.0, 180.0))
                if args.mode == "cyclic" and args.allow_cis_omega and (
                    p.residue(i).name3().strip() == "PRO" or rng.random() < 0.2
                ):
                    p.set_omega(i, rng.uniform(-5.0, 5.0))
                else:
                    p.set_omega(i, 180.0 + rng.uniform(-5.0, 5.0))
                for c in range(1, p.residue(i).nchi() + 1):
                    p.set_chi(c, i, rng.uniform(-180.0, 180.0))

        records = []
        n_samples = max(1, int(args.n_samples))
        for k in range(n_samples):
            p = base_pose.clone()
            randomize_torsions(p)
            if args.mode == "cyclic":
                if pre_min_mover is not None:
                    pre_min_mover.apply(p)
            relax.apply(p)
            sc = float(scorefxn(p))
            rank_sc = float(relax_scorefxn(p))
            cyc_geom = _measure_cyclic_closure(p) if args.mode == "cyclic" else None
            # Heavily penalize any unclosed decoy so a genuinely closed ring always wins
            if cyc_geom is not None and not cyc_geom["ring_closed_ok"]:
                rank_sc += 5000.0
            records.append({"sample": k + 1, "score": sc, "rank_score": rank_sc, "cyc": cyc_geom, "ca": _ca_array(p), "pose": p})
            extra_c = f"  C-N={cyc_geom['c_n_dist_A']:.3f}A ({cyc_geom['closure_isomer']})" if cyc_geom else ""
            print(
                f"[{k + 1:3d}/{n_samples}] score={sc:8.2f} REU  "
                f"best={min(r['score'] for r in records):8.2f} REU{extra_c}  "
                f"({time.time() - t_start:.1f}s)",
                flush=True,
            )

        # Greedy CA-RMSD clustering (identical logic to ncaa_peptide_mac.ipynb)
        order = list(np.argsort([r["rank_score"] for r in records]))
        clusters: list[list[int]] = []
        cluster_of: dict[int, int] = {}
        for idx in order:
            for ci, cl in enumerate(clusters):
                if _kabsch_rmsd(records[idx]["ca"], records[cl[0]]["ca"]) < args.cluster_rmsd:
                    cl.append(idx)
                    cluster_of[idx] = ci + 1
                    break
            else:
                cluster_of[idx] = len(clusters) + 1
                clusters.append([idx])
        clusters.sort(key=lambda cl: records[cl[0]]["score"])

        best_pose = records[order[0]]["pose"]
        best_pdb = out_dir / "best_pose.pdb"
        best_pose.dump_pdb(str(best_pdb))
        if args.mode == "cyclic":
            inject_cyclic_conect(best_pdb)

        cluster_summary = []
        for ci, cl in enumerate(clusters, start=1):
            cpdb = out_dir / f"cluster_{ci}.pdb"
            records[cl[0]]["pose"].dump_pdb(str(cpdb))
            if args.mode == "cyclic":
                inject_cyclic_conect(cpdb)
            cluster_summary.append({
                "cluster": ci,
                "members": len(cl),
                "best_score": round(records[cl[0]]["score"], 3),
                "pdb": cpdb.name,
            })

        # Write scores.csv
        csv_lines = ["sample,score,cluster"]
        for idx, r in enumerate(records):
            csv_lines.append(f"{r['sample']},{r['score']:.4f},{cluster_of[idx]}")
        (out_dir / "scores.csv").write_text("\n".join(csv_lines) + "\n")

        # Score breakdown & per-residue totals
        best_score = float(scorefxn(best_pose))
        energies = best_pose.energies()
        totals = energies.total_energies()
        weighted_terms = []
        for st in scorefxn.get_nonzero_weighted_scoretypes():
            w = float(scorefxn.get_weight(st))
            val = float(totals[st]) * w
            if abs(val) > 0.005:
                weighted_terms.append({"term": name_from_score_type(st), "weighted_reu": round(val, 3)})
        weighted_terms.sort(key=lambda x: x["weighted_reu"])

        per_residue = []
        for i in range(1, best_pose.total_residue() + 1):
            is_prot_bb = bool(best_pose.residue(i).type().is_alpha_aa())
            per_residue.append({
                "index": i,
                "residue": best_pose.residue(i).name3().strip(),
                "is_ncaa": i in ncaa_positions,
                "energy_reu": round(float(energies.residue_total_energy(i)), 3),
                "phi": round(float(best_pose.phi(i)), 1) if is_prot_bb else None,
                "psi": round(float(best_pose.psi(i)), 1) if is_prot_bb else None,
                "omega": round(float(best_pose.omega(i)), 1) if is_prot_bb else None,
            })

        # PDB round-trip verification (reload best_pose.pdb via PyRosetta)
        rt_ok = False
        rt_error = None
        rt_score = None
        try:
            reloaded = pyrosetta.pose_from_pdb(str(best_pdb))
            rt_score = round(float(scorefxn(reloaded)), 3)
            rt_ok = reloaded.total_residue() == n_res and math.isfinite(rt_score)
        except Exception as exc:
            rt_error = str(exc)

        # Cyclic bond geometry check (C of last residue -> N of first residue)
        cyclic_closure = _measure_cyclic_closure(best_pose) if args.mode == "cyclic" else None
        cyclic_bond_dist = cyclic_closure["c_n_dist_A"] if cyclic_closure else None

        ncaa_checks = [_inspect_ncaa_residue(best_pose, pos) for pos in ncaa_positions]

        # Optional AmberTools tleap + OpenMM GBn2 check
        amber_check = None
        if args.run_amber and staged["prepin"] and staged["frcmod"]:
            amber_check = _run_amber_openmm_check(
                best_pdb=best_pdb,
                prepin=staged["prepin"],
                frcmod=staged["frcmod"],
                mode=args.mode,
                n_res=n_res,
                stage_dir=stage_dir,
                md_ps=args.md_ps,
                gaff2_frcmod=staged["gaff2_frcmod"],
            )
            if amber_check.get("md_final_pdb") and Path(amber_check["md_final_pdb"]).is_file():
                dst_md = out_dir / "md_final.pdb"
                shutil.copy2(amber_check["md_final_pdb"], dst_md)
                if args.mode == "cyclic":
                    inject_cyclic_conect(dst_md)
                amber_check["md_final_pdb"] = str(dst_md)

        scores_arr = np.array([r["score"] for r in records], dtype=float)
        seq_str = "-".join(best_pose.residue(i).name3().strip() for i in range(1, n_res + 1))
        summary = {
            "ok": True,
            "mode": args.mode,
            "tag": args.tag.strip().upper(),
            "sequence": f"cyclo({seq_str})" if args.mode == "cyclic" else seq_str,
            "ncaa_positions": ncaa_positions,
            "n_samples": n_samples,
            "relax_repeats": args.relax_repeats,
            "rotamers_loaded": staged["rotamers"] is not None,
            "initial_score_reu": round(initial_score, 3),
            "best_score_reu": round(best_score, 3),
            "median_score_reu": round(float(np.median(scores_arr)), 3),
            "max_score_reu": round(float(scores_arr.max()), 3),
            "cyclic_bond_C_N_A": cyclic_bond_dist,
            "cyclic_closure": cyclic_closure,
            "pdb_roundtrip_ok": rt_ok,
            "pdb_roundtrip_score_reu": rt_score,
            "pdb_roundtrip_error": rt_error,
            "ncaa_checks": ncaa_checks,
            "clusters": cluster_summary,
            "weighted_terms": weighted_terms,
            "per_residue": per_residue,
            "sample_scores": [
                {"sample": r["sample"], "score": round(r["score"], 3), "cluster": cluster_of[idx]}
                for idx, r in enumerate(records)
            ],
            "amber_openmm": amber_check,
            "elapsed_s": round(time.time() - t_start, 2),
            "best_pdb": str(best_pdb),
        }
        (out_dir / "bench_result.json").write_text(json.dumps(summary, indent=2))
        print(f"DONE: {summary['sequence']} best={summary['best_score_reu']:.2f} REU in {summary['elapsed_s']}s")
        return 0
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
