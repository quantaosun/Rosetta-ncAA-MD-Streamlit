#!/usr/bin/env python3
"""Support-all-residue workflow for PyRosetta.notebooks examples.

This module integrates Rosetta-ncAA-MD-Streamlit's residue-agnostic ncAA parameter files
into the basic PyRosetta workflows taught by RosettaCommons/PyRosetta.notebooks:

    * Chapter 2  - Pose/residue basics and protein geometry
    * Chapter 3  - Score functions and residue energy breakdown
    * Chapter 5  - Refinement / minimization / FastRelax
    * Chapter 6  - Side-chain chi sampling, packing, design tasks and resfiles
    * Chapter 8/16.10 - custom `.params` loading via `-extra_res_fa`
    * Chapter 9  - optional head-to-tail cyclic closure smoke test

No residue tag is hard-coded.  Any valid ncAA `.params` file can be supplied,
or every published parameter set under `params/ncaa/` can be run in one pass.

There are two CLI subcommands:

    catalog   Scan a PyRosetta.notebooks checkout and report which notebooks
              are relevant to ncAA residues, which already mention/use custom
              params or non-canonical residues, and how each notebook maps to
              this workflow.
    run       Run the end-to-end PyRosettaNotebooks integration workflow for
              one `.params` file or for all published ncAA parameter sets.

Examples:

    python scripts/ncaa/pyrosetta_notebooks_workflow.py catalog \
        --out-md docs/pyrosetta_notebooks_ncaa_coverage.md

    python scripts/ncaa/pyrosetta_notebooks_workflow.py run \
        --params params/ncaa/3YM/3YM.params \
        --tag 3YM --sequence AAAAA --ncaa-index 3 \
        --out-dir /tmp/ncaa_notebooks_workflow

    python scripts/ncaa/pyrosetta_notebooks_workflow.py run \
        --all-published --out-dir /tmp/ncaa_notebooks_all
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_SET = set(AA3_TO_1.values())

NCA_PATTERNS = {
    "custom_params": re.compile(r"extra_res_fa|\.fa\.params|ligand_params|params_file|(?<!maps)\.params\b", re.I),
    "noncanonical_mention": re.compile(
        r"non[-\s]?canonical|non[-\s]?natural|non[-\s]?standard|unnatural|\bncAA\b|D[-\s]?amino",
        re.I,
    ),
    "residue_ops": re.compile(
        r"MutateResidue|annotated_sequence|\bD_AA\b|\bL_AA\b|extra_res_fa", re.I
    ),
}

API_KEYWORDS = [
    "pose_from_pdb", "pose_from_sequence", "pose_from_file", "pose_from_rcsb",
    "annotated_sequence", "MutateResidue", "FastRelax", "PackRotamers",
    "MinMover", "get_fa_scorefxn", "ref2015", "extra_res_fa", "pyrosetta.init",
    "phi()", "psi()", "omega", "set_chi", "get_chi", "ResidueSelector",
    "TaskFactory", "Docking", "LoopModel", "GenKIC", "Sym", "Glycan", "RNA",
    "Antibody", "PyRosettaCluster", ".params",
]



# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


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
    u = _sub(a, b)
    v = _sub(c, b)
    du, dv = _norm(u), _norm(v)
    if du < 1e-8 or dv < 1e-8:
        return float("nan")
    cos_t = max(-1.0, min(1.0, _dot(u, v) / (du * dv)))
    return math.degrees(math.acos(cos_t))


def classify_3d_chirality(
    pos_n: tuple[float, float, float],
    pos_ca: tuple[float, float, float],
    pos_c: tuple[float, float, float],
    pos_r: tuple[float, float, float],
    pos_ha: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Geometric L/D at CA from 3D coordinates (independent of CIP priorities)."""
    v_n = _sub(pos_n, pos_ca)
    v_c = _sub(pos_c, pos_ca)
    v_r = _sub(pos_r, pos_ca)
    det_val = _dot(v_n, _cross(v_c, v_r))
    if abs(det_val) < 0.25:
        chir = "PLANAR_OR_DISTORTED"
    elif det_val > 0:
        chir = "L"
    else:
        chir = "D"
    return {"chirality": chir, "signed_volume": round(det_val, 4)}


# ---------------------------------------------------------------------------
# Params metadata, staging, sequence parsing
# ---------------------------------------------------------------------------
def read_params_tag(params_path: Path | str) -> str:
    for line in Path(params_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("NAME "):
            parts = line.split()
            if len(parts) >= 2:
                return parts[1].strip().upper()
    return Path(params_path).stem.upper()


def read_params_metadata(params_path: Path | str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": None,
        "properties": [],
        "chi_count": 0,
        "natoms": 0,
        "net_formal_charge": None,
        "rotamer_aa": None,
        "backbone_aa": None,
        "pdb_rotamers": None,
        "expected_chirality": None,
        "expected_aromatic": None,
    }
    for raw in Path(params_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if line.startswith("NAME ") and parts[1:]:
            meta["name"] = parts[1]
        elif line.startswith("ATOM "):
            meta["natoms"] += 1
        elif line.startswith("CHI "):
            meta["chi_count"] += 1
        elif line.startswith("PROPERTIES "):
            meta["properties"] = parts[1:]
        elif line.startswith("NET_FORMAL_CHARGE"):
            try:
                meta["net_formal_charge"] = int(parts[-1])
            except (ValueError, IndexError):
                pass
        elif line.startswith("ROTAMER_AA ") and len(parts) > 1:
            meta["rotamer_aa"] = parts[1]
        elif line.startswith("BACKBONE_AA ") and len(parts) > 1:
            meta["backbone_aa"] = parts[1]
        elif line.startswith("PDB_ROTAMERS ") and len(parts) > 1:
            meta["pdb_rotamers"] = parts[1]
    props = set(meta["properties"])
    if "L_AA" in props:
        meta["expected_chirality"] = "L"
    elif "D_AA" in props:
        meta["expected_chirality"] = "D"
    if "AROMATIC" in props:
        meta["expected_aromatic"] = True
    elif "ALIPHATIC" in props:
        meta["expected_aromatic"] = False
    return meta


def stage_params_for_pyrosetta(params_path: Path | str, stage_dir: Path | str) -> dict[str, Path | None]:
    """Copy a params file (+ optional PDB_ROTAMERS sidecar) into a space-free directory."""
    params_path = Path(params_path).resolve()
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_params = stage_dir / params_path.name
    shutil.copy2(params_path, staged_params)

    text = staged_params.read_text(encoding="utf-8", errors="replace")
    rot_ref = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("PDB_ROTAMERS "):
            rot_ref = s.split(None, 1)[1].strip()
            break

    staged_rotamers = None
    if rot_ref:
        candidates = [
            params_path.parent / rot_ref,
            params_path.parent / Path(rot_ref).name,
        ]
        src = next((c for c in candidates if c.is_file()), None)
        if src is not None:
            staged_rotamers = stage_dir / src.name
            shutil.copy2(src, staged_rotamers)
            if src.name != rot_ref:
                lines = []
                for ln in text.splitlines():
                    if ln.strip().startswith("PDB_ROTAMERS "):
                        ln = f"PDB_ROTAMERS {src.name}"
                    lines.append(ln)
                staged_params.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"params": staged_params, "rotamers": staged_rotamers}


def parse_sequence_spec(
    spec: str,
    tag: str,
    ncaa_index: int | None = None,
) -> tuple[str, list[int]]:
    """Parse a 1-letter template (AAAAA / AAXAA) or dash-separated 3-letter tokens.

    Returns the canonical 1-letter template and 1-based positions that should be
    mutated to the supplied ncAA tag.  No residue tag is hard-coded.
    """
    raw = spec.strip().upper()
    tag = tag.strip().upper()
    if not raw:
        raise ValueError("Sequence cannot be empty.")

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
                    f"Unrecognized residue token '{tok}' (expected canonical AA or '{tag}')."
                )
        if not positions and ncaa_index is not None:
            if not (1 <= ncaa_index <= len(letters)):
                raise ValueError(f"ncaa_index {ncaa_index} outside 1..{len(letters)}")
            positions = [ncaa_index]
        if not positions:
            positions = [max(1, (len(letters) + 1) // 2)]
        return "".join(letters), positions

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
        if ncaa_index is None:
            ncaa_index = max(1, (len(letters) + 1) // 2)
        if not (1 <= ncaa_index <= len(letters)):
            raise ValueError(f"ncaa_index {ncaa_index} outside 1..{len(letters)}")
        positions = [ncaa_index]
    return "".join(letters), positions


# ---------------------------------------------------------------------------
# PyRosetta inspection helpers (work on any PyRosetta pose/residue)
# ---------------------------------------------------------------------------
def _xyz(pt: Any) -> tuple[float, float, float]:
    return (float(pt.x), float(pt.y), float(pt.z))


def residue_basics(pose: Any, res_index: int) -> dict[str, Any]:
    rsd = pose.residue(res_index)
    rt = rsd.type()
    flags: dict[str, Any] = {}
    for name in ("is_polymer", "is_protein", "is_alpha_aa", "is_l_aa", "is_d_aa", "is_aromatic"):
        try:
            val = getattr(rt, name)()
            flags[name] = bool(val)
        except Exception:
            flags[name] = None
    try:
        rotlib = rt.rotamer_library_specification()
        rotlib_name = type(rotlib).__name__ if rotlib is not None else None
    except Exception:
        rotlib_name = None
    atom_names = []
    try:
        atom_names = [rsd.atom_name(i).strip() for i in range(1, rsd.natoms() + 1)]
    except Exception:
        pass
    pdb_info: dict[str, Any] = {}
    try:
        info = pose.pdb_info()
        if info is not None:
            pdb_info["pdb_string"] = info.pose2pdb(res_index)
            pdb_info["chain"] = info.chain(res_index)
            pdb_info["pdb_resnum"] = int(info.number(res_index))
    except Exception:
        pass
    return {
        "pose_index": res_index,
        "name3": rsd.name3().strip(),
        "full_name": rsd.name(),
        "natoms": int(rsd.natoms()),
        "nchi": int(rsd.nchi()),
        "flags": flags,
        "rotamer_library_specification": rotlib_name,
        "atom_names": atom_names,
        "pdb_info": pdb_info,
        "sequence": pose.sequence(),
        "annotated_sequence": pose.annotated_sequence(),
    }


def geometry_metrics(pose: Any, res_index: int) -> dict[str, Any]:
    rsd = pose.residue(res_index)
    pts = {}
    for atom in ("N", "CA", "C", "O"):
        if rsd.has(atom):
            pts[atom] = _xyz(rsd.xyz(atom))

    def dist(a: str, b: str) -> float | None:
        if a in pts and b in pts:
            return round(_norm(_sub(pts[a], pts[b])), 4)
        return None

    angle = None
    if all(k in pts for k in ("N", "CA", "C")):
        angle = round(bond_angle_deg(pts["N"], pts["CA"], pts["C"]), 2)

    phi = psi = omega = None
    for label, fn in (("phi", pose.phi), ("psi", pose.psi), ("omega", pose.omega)):
        try:
            val = round(float(fn(res_index)), 2)
            if label == "phi":
                phi = val
            elif label == "psi":
                psi = val
            else:
                omega = val
        except Exception:
            pass

    nchi = int(rsd.nchi())
    chis = []
    for i in range(1, nchi + 1):
        try:
            chis.append(round(float(rsd.chi(i)), 2))
        except Exception:
            chis.append(None)

    chir3d = None
    sidechain_first = None
    ha_pt = None
    if "CA" in pts and "N" in pts and "C" in pts:
        try:
            ca_idx = rsd.atom_index("CA")
            for nbr in rsd.bonded_neighbor(ca_idx):
                nm = rsd.atom_name(nbr).strip()
                if nm not in ("N", "C") and not rsd.atom_is_hydrogen(nbr):
                    sidechain_first = nm
                    r_pt = _xyz(rsd.xyz(nbr))
                    break
            else:
                r_pt = None
            ha_name = next(
                (rsd.atom_name(i).strip() for i in range(1, rsd.natoms() + 1)
                 if rsd.atom_name(i).strip() in ("HA", "1HA", "HA1")),
                None,
            )
            if ha_name:
                ha_pt = _xyz(rsd.xyz(ha_name))
            if r_pt is not None:
                chir3d = classify_3d_chirality(pts["N"], pts["CA"], pts["C"], r_pt, ha_pt)
        except Exception:
            chir3d = None

    return {
        "pose_index": res_index,
        "phi": phi,
        "psi": psi,
        "omega": omega,
        "chis": chis,
        "nchi": nchi,
        "bond_N_CA": dist("N", "CA"),
        "bond_CA_C": dist("CA", "C"),
        "bond_C_O": dist("C", "O"),
        "angle_N_CA_C": angle,
        "first_sidechain_heavy_atom": sidechain_first,
        "chirality_3d": chir3d,
    }


def score_breakdown(pose: Any, sfxn: Any, res_index: int) -> dict[str, Any]:
    import pyrosetta

    total = float(sfxn(pose))
    energies = pose.energies()
    res_ev = energies.residue_total_energies(res_index)
    term_names = (
        "fa_atr", "fa_rep", "fa_sol", "fa_intra_rep", "fa_intra_sol_xover4",
        "lk_ball_wtd", "fa_elec", "hbond_sr_bb", "hbond_lr_bb", "hbond_bb_sc",
        "hbond_sc", "fa_dun", "rama_prepro", "p_aa_pp", "omega", "ref",
    )
    terms: dict[str, float] = {}
    st_mod = pyrosetta.rosetta.core.scoring.ScoreType
    for name in term_names:
        try:
            st = getattr(st_mod, name)
            terms[name] = round(float(res_ev[st]), 4)
        except Exception:
            continue
    per_residue = []
    for i in range(1, pose.total_residue() + 1):
        try:
            per_residue.append({
                "index": i,
                "name3": pose.residue(i).name3().strip(),
                "energy_reu": round(float(energies.residue_total_energy(i)), 4),
            })
        except Exception:
            pass
    return {
        "total_score_reu": round(total, 4),
        "residue_index": res_index,
        "residue_total_reu": round(float(energies.residue_total_energy(res_index)), 4),
        "residue_terms": terms,
        "per_residue": per_residue,
    }


# ---------------------------------------------------------------------------
# PyRosettaNotebooks catalog / coverage report
# ---------------------------------------------------------------------------
def _extract_title(cells: list[dict[str, Any]], fallback: str) -> str:
    for cell in cells:
        if cell.get("cell_type") != "markdown":
            continue
        text = "".join(cell.get("source", []))
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("# ") and "<!--" not in s:
                title = s.lstrip("#").strip()
                if title and "NAVIGATION" not in title.upper():
                    return title
    return fallback


def _cell_excerpt(src: str, match: re.Match[str], width: int = 180) -> str:
    start = max(0, match.start() - 60)
    end = min(len(src), match.end() + 90)
    text = " ".join(src[start:end].split())
    return text[:width]


def _classify_notebook(stem: str) -> tuple[str, str]:
    """Return (topic, adaptation_class)."""
    if stem.startswith("01."):
        return "setup_or_meta", "setup_or_meta"
    if stem.startswith(("index", "toc")):
        return "setup_or_meta", "setup_or_meta"
    if stem.startswith("B."):
        return "residue_parameter_reference", "custom_params_reference"
    if stem[0] in "ACD":
        return "appendix", "setup_or_meta"
    if stem.startswith("02.09"):
        return "visualization_viewer", "custom_params_reference"
    if stem.startswith("02."):
        return "pose_residue_and_geometry", "direct_core"
    if stem.startswith("03."):
        return "score_functions", "direct_core"
    if stem.startswith("04."):
        return "folding", "domain_specific_adaptable"
    if stem.startswith("05."):
        return "refinement", "direct_core"
    if stem.startswith("06."):
        return "packing_design_relax", "direct_core"
    if stem.startswith("07."):
        return "docking", "domain_specific_adaptable"
    if stem.startswith("08."):
        return "ligand_params_docking", "custom_params_reference"
    if stem.startswith("09."):
        return "loop_modeling", "domain_specific_adaptable"
    if stem.startswith(("10.", "11.")):
        return "symmetry_density", "domain_specific_adaptable"
    if stem.startswith("12."):
        return "antibodies", "domain_specific_adaptable"
    if stem.startswith("13."):
        return "glycans", "domain_specific_adaptable"
    if stem.startswith("14."):
        return "rna", "domain_specific_adaptable"
    if stem.startswith("15."):
        return "membrane", "domain_specific_adaptable"
    if stem.startswith("16.10"):
        return "ligand_params_cluster", "custom_params_reference"
    if stem.startswith("16."):
        return "parallel_distributed", "domain_specific_adaptable"
    return "other", "domain_specific_adaptable"


def _scan_notebook(path: Path, notebooks_root: Path) -> dict[str, Any]:
    rel = str(path.relative_to(notebooks_root))
    data = _load_json(path)
    cells = data.get("cells", []) if isinstance(data, dict) else []
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    code_text = "\n".join("".join(c.get("source", [])) for c in code_cells)
    md_text = "\n".join("".join(c.get("source", [])) for c in md_cells)

    apis = [k for k in API_KEYWORDS if k in code_text or k in md_text]
    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") not in ("code", "markdown"):
            continue
        src = "".join(cell.get("source", []))
        for kind, pat in NCA_PATTERNS.items():
            m = pat.search(src)
            if not m:
                continue
            excerpt = _cell_excerpt(src, m)
            key = (kind, excerpt[:90])
            if key in seen:
                continue
            seen.add(key)
            # Ignore purely procedural references to "params" unless a params file is involved.
            if kind == "custom_params" and not re.search(
                r"\.params|extra_res_fa|ligand_params|params_file", src, re.I
            ):
                continue
            hits.append({
                "cell": idx,
                "cell_type": cell.get("cell_type"),
                "kind": kind,
                "excerpt": excerpt,
            })

    stem = path.stem
    topic, adaptation = _classify_notebook(stem)
    runnable = adaptation == "direct_core"
    return {
        "notebook": rel,
        "chapter": stem.split("-")[0],
        "title": _extract_title(cells, stem),
        "topic": topic,
        "adaptation": adaptation,
        "runnable_in_workflow": runnable,
        "n_code_cells": len(code_cells),
        "n_markdown_cells": len(md_cells),
        "apis": apis,
        "ncaa_hits": hits,
    }


def _git_commit(repo: Path) -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def build_catalog(notebooks_repo: Path) -> dict[str, Any]:
    notebooks_dir = notebooks_repo / "notebooks"
    if not notebooks_dir.is_dir():
        raise FileNotFoundError(f"Not a PyRosetta.notebooks checkout: {notebooks_repo}")
    records = []
    for path in sorted(notebooks_dir.glob("*.ipynb")):
        if path.name.startswith("."):
            continue
        try:
            records.append(_scan_notebook(path, notebooks_repo))
        except Exception as exc:
            records.append({
                "notebook": str(path.relative_to(notebooks_repo)),
                "title": path.stem,
                "error": f"{type(exc).__name__}: {exc}",
                "ncaa_hits": [],
                "adaptation": "unreadable",
                "runnable_in_workflow": False,
                "apis": [],
            })
    adaptation_counts: dict[str, int] = {}
    topic_counts: dict[str, int] = {}
    for r in records:
        adaptation_counts[r.get("adaptation", "unknown")] = adaptation_counts.get(r.get("adaptation", "unknown"), 0) + 1
        topic_counts[r.get("topic", "unknown")] = topic_counts.get(r.get("topic", "unknown"), 0) + 1
    existing = [
        r for r in records
        if any(h.get("kind") in ("custom_params", "noncanonical_mention") for h in r.get("ncaa_hits", []))
    ]
    residue_ops_only = [
        r["notebook"] for r in records
        if r.get("ncaa_hits")
        and all(h.get("kind") == "residue_ops" for h in r.get("ncaa_hits", []))
    ]
    return {
        "notebooks_repo": str(notebooks_repo),
        "git_commit": _git_commit(notebooks_repo),
        "scanned_notebooks": len(records),
        "adaptation_counts": adaptation_counts,
        "topic_counts": topic_counts,
        "notebooks_with_ncaa_or_custom_param_references": [r["notebook"] for r in existing],
        "notebooks_with_canonical_residue_ops_only": residue_ops_only,
        "notebooks": records,
    }


def catalog_markdown(catalog: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# PyRosetta.notebooks ncAA coverage and support-all-residue integration")
    lines.append("")
    lines.append(f"- **Checkout:** `{Path(catalog['notebooks_repo']).name}` (local PyRosetta.notebooks checkout)")
    if catalog.get("git_commit"):
        lines.append(f"- **Commit:** `{catalog['git_commit']}`")
    lines.append(f"- **Notebooks scanned:** {catalog['scanned_notebooks']}")
    lines.append("- **Generated by:** `scripts/ncaa/pyrosetta_notebooks_workflow.py catalog`")
    lines.append("")
    lines.append("## Does PyRosetta.notebooks already contain an end-to-end ncAA example?")
    lines.append("")
    existing = [
        r for r in catalog["notebooks"]
        if any(h.get("kind") in ("custom_params", "noncanonical_mention") for h in r.get("ncaa_hits", []))
    ]
    if not existing:
        lines.append("No non-canonical residue/custom-params references were found.")
    else:
        lines.append(
            "**No end-to-end non-canonical amino-acid parameterization/insertion "
            "workflow exists in the repository.** The notebooks below contain "
            "non-canonical-residue mentions or custom `.params` loading, mostly "
            "for small-molecule ligands or built-in noncanonical residues:"
        )
        lines.append("")
        lines.append("| Notebook | Title | Reference type(s) | Example excerpt |")
        lines.append("|---|---|---|---|")
        for r in existing:
            relevant_hits = [
                h for h in r.get("ncaa_hits", [])
                if h.get("kind") in ("custom_params", "noncanonical_mention")
            ]
            kinds = sorted({h["kind"] for h in relevant_hits})
            shown = []
            seen_excerpts = set()
            for h in relevant_hits:
                if h["excerpt"] in seen_excerpts:
                    continue
                seen_excerpts.add(h["excerpt"])
                shown.append(h["excerpt"])
                if len(shown) >= 2:
                    break
            excerpt = " / ".join(f"`{x}`" for x in shown)
            lines.append(
                f"| `{r['notebook']}` | {r.get('title', '')} | "
                f"{', '.join(kinds)} | {excerpt} |"
            )
    lines.append("")
    lines.append("### Key observations")
    lines.append("")
    lines.append(
        "- `16.10-PyRosettaCluster-Ligand-params.ipynb` is the closest existing "
        "example: it shows `pyrosetta.distributed.init(\"-extra_res_fa ...\")` "
        "for a **ligand** (`TPA.*.fa.params`) with PyRosettaCluster, not an "
        "amino-acid polymer residue workflow."
    )
    lines.append(
        "- `02.09-Visualization-and-pyrosetta.distributed.viewer.ipynb` mentions "
        "built-in non-canonical residue `CRO` and how to load custom `.params` "
        "for visualization only."
    )
    lines.append(
        "- `02.01-Pose-Basics.ipynb` mentions non-canonical residues only in the "
        "`annotated_sequence()` discussion; there is no mutation/parameterization "
        "workflow."
    )
    lines.append(
        "- `08.00/08.01/08.02` and `16.05` use `-extra_res_fa` for the same small "
        "molecule ligand `TPA`; `B.00-Appendix-B.ipynb` shows canonical residue "
        "parameter files (THR) only."
    )
    lines.append(
        "- No notebook demonstrates parameterizing an arbitrary ncAA from "
        "SMILES/structure, loading its polymer `.params`, mutating it into a "
        "peptide, scoring/packing/relaxing it, and writing/reloading a PDB."
    )
    lines.append(
        "- Note: `noncanonical_mention` hits can also refer to noncanonical RNA "
        "base pairs or flexible/noncanonical backbones (e.g. 14.00 RNA Basics, "
        "09.01 GenKIC), not to amino-acid residue parameterization."
    )
    if catalog.get("notebooks_with_canonical_residue_ops_only"):
        lines.append(
            "- These notebooks contain canonical `MutateResidue`/residue-API "
            "usage only (no ncAA-specific example): "
            + ", ".join(f"`{n}`" for n in catalog["notebooks_with_canonical_residue_ops_only"])
            + "."
        )
    lines.append("")
    lines.append("## Support-all-residue integration workflow")
    lines.append("")
    lines.append(
        "`scripts/ncaa/pyrosetta_notebooks_workflow.py run` adapts the core "
        "PyRosetta.notebooks chapters to **any** supplied ncAA `.params` file "
        "(no tag is hard-coded):"
    )
    lines.append("")
    lines.append("| Workflow stage | PyRosetta.notebooks examples covered |")
    lines.append("|---|---|")
    lines.append(
        "| `params_and_pose_basics` | 02.01 Pose Basics; 02.02 Working with Pose "
        "Residues; 08.00/16.10 custom `.params` loading via `-extra_res_fa` |"
    )
    lines.append(
        "| `geometry` | 02.05 Protein Geometry; 02.04 spatial features "
        "(phi/psi/omega/chi, backbone lengths/angles, 3D L/D check, torsion setters) |"
    )
    lines.append(
        "| `scoring` | 03.00–03.02 score functions, per-residue energy terms |"
    )
    lines.append(
        "| `sidechain_conformations` | 06.01 chi angles / `set_chi` / `fa_dun` |"
    )
    lines.append(
        "| `packing_design_resfile` | 06.02/06.03 `TaskFactory`, "
        "`RestrictToRepacking`, `PackRotamersMover`, `ReadResfile`/`PIKAA` task |"
    )
    lines.append(
        "| `refinement_pdb_roundtrip` | 05.01/05.02 `FastRelax`; PDB dump/reload "
        "with the ncAA params (`02.06/02.07` visualization round-trip analog) |"
    )
    lines.append(
        "| optional `cyclic_closure` | head-to-tail macrocycle adapter (09.01 loop/"
        "closure theme), enabled with `--with-cyclic` |"
    )
    lines.append("")
    lines.append("### Run")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "python scripts/ncaa/pyrosetta_notebooks_workflow.py catalog \\\n"
        "  --notebooks-repo /path/to/PyRosetta.notebooks \\\n"
        "  --out-md docs/pyrosetta_notebooks_ncaa_coverage.md"
    )
    lines.append(
        "python scripts/ncaa/pyrosetta_notebooks_workflow.py run \\\n"
        "  --params params/ncaa/<TAG>/<TAG>.params --tag <TAG> \\\n"
        "  --sequence AAAAA --ncaa-index 3 --out-dir /tmp/ncaa_notebooks_workflow"
    )
    lines.append(
        "python scripts/ncaa/pyrosetta_notebooks_workflow.py run \\\n"
        "  --all-published --out-dir /tmp/ncaa_notebooks_all_published"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "Companion interactive notebook: "
        "`notebooks/pyrosetta_notebooks_ncaa_workflow.ipynb`"
    )
    lines.append("")
    lines.append("## Full notebook coverage catalog")
    lines.append("")
    lines.append("| Notebook | Title | Topic | Adaptation class | Executed in core workflow | ncAA/custom-param hits |")
    lines.append("|---|---|---|---|---|---|")
    for r in catalog["notebooks"]:
        hits = r.get("ncaa_hits", [])
        hit_summary = ", ".join(sorted({h["kind"] for h in hits})) if hits else "—"
        lines.append(
            f"| `{r['notebook']}` | {r.get('title', '')} | {r.get('topic', '')} | "
            f"`{r.get('adaptation', '')}` | "
            f"{'yes' if r.get('runnable_in_workflow') else 'no'} | {hit_summary} |"
        )
    lines.append("")
    lines.append("### Adaptation classes")
    lines.append("")
    lines.append("- `direct_core`: exercised directly by the support-all-residue workflow.")
    lines.append(
        "- `custom_params_reference`: demonstrates or documents custom `.params` "
        "loading/visualization; used as reference for the `-extra_res_fa` integration."
    )
    lines.append(
        "- `domain_specific_adaptable`: domain-specific notebooks (RNA, glycans, "
        "antibodies, docking, symmetry, density, membrane, parallel) where the same "
        "ncAA params can be loaded but the example needs domain-specific setup."
    )
    lines.append("- `setup_or_meta`: installation/setup/appendix/index pages.")
    lines.append("")
    return "\n".join(lines)


def find_notebooks_repo(explicit: str | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    if os.environ.get("PYROSETTA_NOTEBOOKS"):
        candidates.append(Path(os.environ["PYROSETTA_NOTEBOOKS"]).expanduser())
    here = Path(__file__).resolve()
    bases = [Path.cwd(), *here.parents]
    for base in bases:
        for sub in (
            "PyRosetta.notebooks",
            "PyRosettaNotebooks",
            "Rosetta_test/PyRosetta.notebooks",
            "Rosetta_test/PyRosettaNotebooks",
        ):
            candidates.append(base / sub)
        for pat in ("*PyRosetta*notebook*", "Rosetta_test/*PyRosetta*notebook*"):
            try:
                candidates.extend(base.glob(pat))
            except Exception:
                pass
    candidates += [
        Path.home() / "Rosetta_test" / "PyRosetta.notebooks",
        Path.home() / "PyRosetta.notebooks",
    ]
    for c in candidates:
        try:
            if (c / "notebooks").is_dir() and any((c / "notebooks").glob("*.ipynb")):
                return c.resolve()
        except OSError:
            continue
    raise FileNotFoundError(
        "Could not locate a PyRosetta.notebooks checkout. Pass --notebooks-repo "
        "or set PYROSETTA_NOTEBOOKS."
    )


# ---------------------------------------------------------------------------
# End-to-end PyRosetta workflow stages
# ---------------------------------------------------------------------------
def _out_pdb(out_dir: Path | None, pose: Any, name: str, stage_dir: Path) -> str | None:
    if out_dir is None:
        return None
    target = out_dir / name
    pose.dump_pdb(str(target))
    return str(target)


def run_workflow_single(
    params_path: Path | str,
    tag: str | None = None,
    out_dir: Path | str | None = None,
    sequence: str = "AAAAA",
    ncaa_index: int | None = 3,
    with_cyclic: bool = False,
) -> dict[str, Any]:
    """Run the residue-agnostic PyRosettaNotebooks workflow in this process.

    PyRosetta must not already be initialized in the current process; the CLI
    runs each residue in a fresh subprocess (also for --all-published).
    """
    t_start = time.time()
    params_path = Path(params_path).resolve()
    if not params_path.is_file():
        raise FileNotFoundError(f"params file not found: {params_path}")
    tag = (tag or read_params_tag(params_path)).strip().upper()
    out_dir_path = Path(out_dir).resolve() if out_dir else None
    if out_dir_path:
        out_dir_path.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(tempfile.mkdtemp(prefix="ncaa_notebooks_wf_"))
    result: dict[str, Any] = {
        "ok": False,
        "tag": tag,
        "params": str(params_path),
        "sequence": sequence,
        "ncaa_index": ncaa_index,
        "with_cyclic": bool(with_cyclic),
        "stages": [],
        "warnings": [],
        "outputs": {},
        "elapsed_s": None,
    }
    ctx: dict[str, Any] = {}

    def add_stage(stage_id: str, title: str, notebooks: list[str], fn) -> None:
        t0 = time.time()
        try:
            res = fn()
            if not isinstance(res, dict):
                res = {}
            ok = bool(res.pop("ok", True))
            warnings = res.pop("warnings", [])
            if not isinstance(warnings, list):
                warnings = [str(warnings)]
            stage = {
                "id": stage_id,
                "title": title,
                "notebooks": notebooks,
                "ok": ok,
                "warnings": warnings,
                "details": res,
                "elapsed_s": round(time.time() - t0, 2),
            }
        except Exception as exc:
            stage = {
                "id": stage_id,
                "title": title,
                "notebooks": notebooks,
                "ok": False,
                "warnings": [],
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.time() - t0, 2),
            }
        result["stages"].append(stage)
        result["warnings"].extend(stage.get("warnings", []))

    try:
        staged = stage_params_for_pyrosetta(params_path, stage_dir)
        params_meta = read_params_metadata(staged["params"])
        template_1l, positions = parse_sequence_spec(sequence, tag, ncaa_index)
        result["template_sequence_1l"] = template_1l
        result["ncaa_positions"] = positions
        result["params_metadata"] = params_meta
        ctx["staged"] = staged
        ctx["params_meta"] = params_meta
        ctx["template_1l"] = template_1l
        ctx["positions"] = positions

        # Lazy PyRosetta import so catalog works even in a pip-only environment.
        import pyrosetta
        from pyrosetta.rosetta.core.chemical import ChemicalManager

        sfxn_holder: dict[str, Any] = {}

        def get_sfxn():
            if "sfxn" not in sfxn_holder:
                sfxn_holder["sfxn"] = pyrosetta.get_fa_scorefxn()
            return sfxn_holder["sfxn"]

        def _require_pose() -> Any:
            if "pose" not in ctx:
                raise RuntimeError("PyRosetta pose was not initialized by stage 01")
            return ctx["pose"]

        def stage_params_and_pose_basics() -> dict[str, Any]:
            pyrosetta.init(
                extra_options=f"-extra_res_fa {staged['params']} -mute all -ignore_unrecognized_res false",
                silent=True,
            )
            rts = ChemicalManager.get_instance().residue_type_set("fa_standard")
            rt = rts.name_map(tag)
            rt_info = {
                "name": str(rt.name()),
                "natoms": int(rt.natoms()),
                "nchi": int(rt.nchi()),
                "is_polymer": bool(rt.is_polymer()),
                "is_l_aa": bool(rt.is_l_aa()) if hasattr(rt, "is_l_aa") else None,
                "is_d_aa": bool(rt.is_d_aa()) if hasattr(rt, "is_d_aa") else None,
                "is_aromatic": bool(rt.is_aromatic()) if hasattr(rt, "is_aromatic") else None,
                "rotamer_library_specification": (
                    type(rt.rotamer_library_specification()).__name__
                    if rt.rotamer_library_specification() is not None else None
                ),
            }
            from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

            pose = pyrosetta.pose_from_sequence(template_1l)
            for pos in positions:
                MutateResidue(pos, tag).apply(pose)
            ctx["pose"] = pose

            inserted = []
            for pos in positions:
                rsd = pose.residue(pos)
                name3 = rsd.name3().strip()
                full = rsd.name()
                if name3 != tag and tag not in full:
                    raise RuntimeError(
                        f"MutateResidue inserted '{full}' at position {pos}, expected tag '{tag}'"
                    )
                inserted.append({"position": pos, "name3": name3, "full_name": full})
            baselines = [residue_basics(pose, pos) for pos in positions]
            result["outputs"]["pose_basics_pdb"] = _out_pdb(out_dir_path, pose, "01_pose_basics.pdb", stage_dir)

            warnings: list[str] = []
            exp_arom = params_meta.get("expected_aromatic")
            if exp_arom is not None and rt_info["is_aromatic"] != exp_arom:
                warnings.append(
                    f"ResidueType is_aromatic={rt_info['is_aromatic']} disagrees with "
                    f"params PROPERTIES expected_aromatic={exp_arom}"
                )
            for base in baselines:
                flags = base.get("flags", {})
                if flags.get("is_d_aa") and params_meta.get("expected_chirality") == "L":
                    warnings.append(
                        f"Residue {tag} is flagged D_AA in PyRosetta while params says L_AA"
                    )
                if not base.get("rotamer_library_specification"):
                    warnings.append(f"Residue {tag} has no rotamer library specification")
            return {
                "ok": True,
                "warnings": sorted(set(warnings)),
                "residue_type": rt_info,
                "inserted": inserted,
                "residue_basics": baselines,
                "annotated_sequence": pose.annotated_sequence(),
                "sequence": pose.sequence(),
                "n_residues": int(pose.total_residue()),
            }

        add_stage(
            "01_params_and_pose_basics",
            "Load params via -extra_res_fa, insert ncAA into peptide, inspect pose/residue basics",
            [
                "02.01-Pose-Basics.ipynb",
                "02.02-Working-with-Pose-Residues.ipynb",
                "08.00-Ligand-Docking-PyRosetta.ipynb",
                "16.10-PyRosettaCluster-Ligand-params.ipynb",
            ],
            stage_params_and_pose_basics,
        )

        def stage_geometry() -> dict[str, Any]:
            pose = _require_pose()
            metrics = [geometry_metrics(pose, pos) for pos in positions]
            warnings: list[str] = []
            exp_chir = params_meta.get("expected_chirality")
            for m in metrics:
                c3 = m.get("chirality_3d")
                if exp_chir and c3 and c3.get("chirality") not in (exp_chir, "PLANAR_OR_DISTORTED"):
                    warnings.append(
                        f"Position {m['pose_index']}: 3D chirality {c3['chirality']} "
                        f"disagrees with params expected {exp_chir} (signed_volume={c3['signed_volume']})"
                    )
                ang = m.get("angle_N_CA_C")
                if ang is not None and not (105.0 <= ang <= 118.0):
                    warnings.append(
                        f"Position {m['pose_index']}: N-CA-C angle {ang} deg outside ideal range 105-118"
                    )
            mutation_test = {}
            try:
                clone = pose.clone()
                pos = positions[0]
                clone.set_phi(pos, -60.0)
                clone.set_psi(pos, -45.0)
                mutation_test = {
                    "ok": True,
                    "phi_after": round(float(clone.phi(pos)), 2),
                    "psi_after": round(float(clone.psi(pos)), 2),
                }
            except Exception as exc:
                mutation_test = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return {
                "ok": True,
                "warnings": sorted(set(warnings)),
                "geometry": metrics,
                "torsion_setter_test": mutation_test,
            }

        add_stage(
            "02_geometry",
            "Protein geometry: phi/psi/omega, chi angles, backbone bonds/angles, 3D L/D chirality",
            [
                "02.04-Getting-Spatial-Features-from-Pose.ipynb",
                "02.05-Protein-Geometry.ipynb",
            ],
            stage_geometry,
        )

        def stage_scoring() -> dict[str, Any]:
            pose = _require_pose()
            sfxn = get_sfxn()
            breakdowns = [score_breakdown(pose, sfxn, pos) for pos in positions]
            for b in breakdowns:
                if not math.isfinite(b["total_score_reu"]):
                    raise RuntimeError(f"Non-finite score: {b['total_score_reu']}")
            return {
                "ok": True,
                "score_function": "fa_standard / ref2015 default (get_fa_scorefxn())",
                "breakdowns": breakdowns,
            }

        add_stage(
            "03_scoring",
            "Score-function basics and per-residue energy breakdown",
            [
                "03.00-Rosetta-Energy-Score-Functions.ipynb",
                "03.01-Score-Function-Basics.ipynb",
                "03.02-Analyzing-energy-between-residues.ipynb",
            ],
            stage_scoring,
        )

        def stage_sidechain() -> dict[str, Any]:
            pose = _require_pose()
            sfxn = get_sfxn()
            pos = positions[0]
            rsd = pose.residue(pos)
            nchi = int(rsd.nchi())
            initial_chis = [round(float(rsd.chi(i)), 2) for i in range(1, nchi + 1)]
            sfxn(pose)
            try:
                from pyrosetta.rosetta.core.scoring import ScoreType
                fa_dun_before = round(float(pose.energies().residue_total_energies(pos)[ScoreType.fa_dun]), 4)
            except Exception:
                fa_dun_before = None
            if nchi == 0:
                return {
                    "ok": True,
                    "warnings": [],
                    "nchi": 0,
                    "note": "No chi angles defined for this residue; set_chi/fa_dun test skipped.",
                    "fa_dun_before": fa_dun_before,
                    "fa_dun_after": None,
                }
            chi_pose = pose.clone()
            for i in range(1, nchi + 1):
                chi_pose.set_chi(i, pos, 180.0)
            sfxn(chi_pose)
            after_chis = [round(float(chi_pose.residue(pos).chi(i)), 2) for i in range(1, nchi + 1)]
            try:
                from pyrosetta.rosetta.core.scoring import ScoreType
                fa_dun_after = round(float(chi_pose.energies().residue_total_energies(pos)[ScoreType.fa_dun]), 4)
            except Exception:
                fa_dun_after = None
            return {
                "ok": True,
                "warnings": [],
                "nchi": nchi,
                "initial_chis": initial_chis,
                "after_set_chi_180": after_chis,
                "fa_dun_before": fa_dun_before,
                "fa_dun_after": fa_dun_after,
                "delta_fa_dun": (
                    round(fa_dun_after - fa_dun_before, 4)
                    if fa_dun_before is not None and fa_dun_after is not None else None
                ),
            }

        add_stage(
            "04_sidechain_conformations",
            "Side-chain chi access, set_chi, and Dunbrack fa_dun energy response",
            ["06.01-Side-Chain-Conformations-and-Dunbrack-Energies.ipynb"],
            stage_sidechain,
        )

        def stage_packing_design() -> dict[str, Any]:
            from pyrosetta.rosetta.core.pack.task import TaskFactory
            from pyrosetta.rosetta.core.pack.task.operation import (
                IncludeCurrent,
                InitializeFromCommandline,
                ReadResfile,
                RestrictToRepacking,
            )
            from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover

            pose = _require_pose()
            sfxn = get_sfxn()
            pos = positions[0]
            warnings: list[str] = []

            pack_pose = pose.clone()
            nchi = int(pack_pose.residue(pos).nchi())
            for i in range(1, nchi + 1):
                pack_pose.set_chi(i, pos, 180.0)
            score_before = float(sfxn(pack_pose))

            tf = TaskFactory()
            tf.push_back(InitializeFromCommandline())
            tf.push_back(IncludeCurrent())
            tf.push_back(RestrictToRepacking())
            task = tf.create_task_and_apply_taskoperations(pack_pose)
            packable = bool(task.pack_residue(pos))
            designable_in_repack_task = bool(task.design_residue(pos))
            PackRotamersMover(sfxn, task).apply(pack_pose)
            score_after = float(sfxn(pack_pose))
            result["outputs"]["packed_pdb"] = _out_pdb(out_dir_path, pack_pose, "02_packed.pdb", stage_dir)

            selector_info: dict[str, Any] = {}
            try:
                import pyrosetta.rosetta.core.select.residue_selector as rs
                sel = rs.ResidueIndexSelector()
                sel.set_index(pos)
                sel_vec = sel.apply(pose)
                selected = [i for i in range(1, pose.total_residue() + 1) if sel_vec[i]]
                selector_info = {"selector": "ResidueIndexSelector", "selected": selected}
            except Exception as exc:
                selector_info = {"selector_error": f"{type(exc).__name__}: {exc}"}

            resfile_info: dict[str, Any] = {}
            try:
                resfile_path = stage_dir / "workflow_task.resfile"
                # PIKAA needs the bracket/full-base-name form for arbitrary
                # ncAA tags (and X-prefixed tags otherwise trigger Rosetta's
                # wildcard parser error).
                resfile_path.write_text(
                    f"NATAA\nstart\n{pos} A PIKAA X[{tag}]\n", encoding="utf-8"
                )
                tf_res = TaskFactory()
                tf_res.push_back(InitializeFromCommandline())
                tf_res.push_back(ReadResfile(str(resfile_path)))
                task_res = tf_res.create_task_and_apply_taskoperations(pose)
                resfile_info = {
                    "resfile": f"{pos} A PIKAA X[{tag}]",
                    "pack_residue": bool(task_res.pack_residue(pos)),
                    "design_residue": bool(task_res.design_residue(pos)),
                }
            except Exception as exc:
                warnings.append(f"Resfile task check failed: {type(exc).__name__}: {exc}")
                resfile_info = {"error": f"{type(exc).__name__}: {exc}"}

            if not selector_info.get("selected") and "selector_error" not in selector_info:
                warnings.append("ResidueIndexSelector did not select the ncAA position")
            return {
                "ok": True,
                "warnings": warnings,
                "score_before_reu": round(score_before, 4),
                "score_after_repack_reu": round(score_after, 4),
                "task": {
                    "pack_residue": packable,
                    "design_residue_under_restrict_to_repacking": designable_in_repack_task,
                },
                "residue_selector": selector_info,
                "resfile_task": resfile_info,
            }

        add_stage(
            "05_packing_design_resfile",
            "TaskFactory/RestrictToRepacking, PackRotamersMover, selector and resfile task for ncAA",
            [
                "06.02-Packing-design-and-regional-relax.ipynb",
                "06.03-Design-with-a-resfile-and-relax.ipynb",
                "06.08-Point-Mutation-Scan.ipynb",
            ],
            stage_packing_design,
        )

        def stage_refinement_roundtrip() -> dict[str, Any]:
            from pyrosetta.rosetta.protocols.relax import FastRelax

            pose = _require_pose()
            sfxn = get_sfxn()
            rel_pose = pose.clone()
            score_before = float(sfxn(rel_pose))
            FastRelax(sfxn, 1).apply(rel_pose)
            score_after = float(sfxn(rel_pose))
            result["outputs"]["relaxed_pdb"] = _out_pdb(out_dir_path, rel_pose, "03_relaxed.pdb", stage_dir)

            roundtrip = {}
            warnings: list[str] = []
            try:
                rt_pdb = stage_dir / "roundtrip.pdb"
                rel_pose.dump_pdb(str(rt_pdb))
                reloaded = pyrosetta.pose_from_pdb(str(rt_pdb))
                reloaded_names = [
                    reloaded.residue(i).name3().strip()
                    for i in range(1, reloaded.total_residue() + 1)
                ]
                rt_score = float(sfxn(reloaded))
                rt_ok = (
                    reloaded.total_residue() == rel_pose.total_residue()
                    and all(
                        (reloaded_names[p - 1] == tag or tag in reloaded.residue(p).name())
                        for p in positions
                    )
                    and math.isfinite(rt_score)
                )
                if out_dir_path:
                    shutil.copy2(rt_pdb, out_dir_path / "04_roundtrip.pdb")
                    result["outputs"]["roundtrip_pdb"] = str(out_dir_path / "04_roundtrip.pdb")
                roundtrip = {
                    "ok": bool(rt_ok),
                    "reloaded_residue_names": reloaded_names,
                    "reloaded_score_reu": round(rt_score, 4),
                    "annotated_sequence": reloaded.annotated_sequence(),
                }
                if not rt_ok:
                    warnings.append("PDB round-trip did not preserve the ncAA residue names")
            except Exception as exc:
                roundtrip = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                warnings.append(f"PDB round-trip failed: {roundtrip['error']}")
            return {
                "ok": True,
                "warnings": warnings,
                "score_before_relax_reu": round(score_before, 4),
                "score_after_relax_reu": round(score_after, 4),
                "delta_score_reu": round(score_after - score_before, 4),
                "pdb_roundtrip": roundtrip,
            }

        add_stage(
            "06_refinement_pdb_roundtrip",
            "High-resolution refinement (FastRelax) and PDB write/reload with ncAA params",
            [
                "05.01-High-Res-Movers.ipynb",
                "05.02-Refinement-Protocol.ipynb",
                "02.06-Visualization-and-PyMOL-Mover.ipynb",
                "02.07-Visualization-and-PyMOL-Mover.PyRosetta-ColabPyMOL-integration.ipynb",
            ],
            stage_refinement_roundtrip,
        )

        if with_cyclic:
            def stage_cyclic() -> dict[str, Any]:
                from pyrosetta.rosetta.core.pose import (
                    remove_lower_terminus_type_from_pose_residue,
                    remove_upper_terminus_type_from_pose_residue,
                )
                from pyrosetta.rosetta.core.scoring import ScoreType
                from pyrosetta.rosetta.protocols.cyclic_peptide import PeptideCyclizeMover
                from pyrosetta.rosetta.protocols.relax import FastRelax
                from pyrosetta.rosetta.protocols.simple_moves import DeclareBond, MutateResidue

                if len(template_1l) >= 4:
                    cyc_template = template_1l
                    cyc_positions = [p for p in positions if 1 <= p <= len(cyc_template)] or [
                        max(1, (len(cyc_template) + 1) // 2)
                    ]
                else:
                    cyc_template = "AGAGA"
                    cyc_positions = [3]
                cpose = pyrosetta.pose_from_sequence(cyc_template)
                for p in cyc_positions:
                    MutateResidue(p, tag).apply(cpose)
                n_res = int(cpose.total_residue())
                remove_lower_terminus_type_from_pose_residue(cpose, 1)
                remove_upper_terminus_type_from_pose_residue(cpose, n_res)
                db = DeclareBond()
                db.set(n_res, "C", 1, "N", False)
                db.apply(cpose)
                PeptideCyclizeMover().apply(cpose)
                relax_sfxn = get_sfxn().clone()
                relax_sfxn.set_weight(ScoreType.atom_pair_constraint, 1.0)
                relax_sfxn.set_weight(ScoreType.angle_constraint, 1.0)
                relax_sfxn.set_weight(ScoreType.dihedral_constraint, 1.0)
                before = float(get_sfxn()(cpose))
                FastRelax(relax_sfxn, 1).apply(cpose)
                after = float(get_sfxn()(cpose))
                c_last = cpose.residue(n_res).xyz("C")
                n_first = cpose.residue(1).xyz("N")
                dist = round(float(c_last.distance(n_first)), 3)
                result["outputs"]["cyclic_pdb"] = _out_pdb(out_dir_path, cpose, "05_cyclic.pdb", stage_dir)
                warnings = []
                if dist > 2.5:
                    warnings.append(f"Cyclic C-N closure distance {dist} A is > 2.5 A")
                return {
                    "ok": True,
                    "warnings": warnings,
                    "template_1l": cyc_template,
                    "ncaa_positions": cyc_positions,
                    "score_before_relax_reu": round(before, 4),
                    "score_after_relax_reu": round(after, 4),
                    "closure_C_N_distance_A": dist,
                }

            add_stage(
                "07_cyclic_closure",
                "Optional head-to-tail cyclic closure smoke test (macrocycle/loop theme)",
                ["09.01-Using-Gen-KIC.ipynb"],
                stage_cyclic,
            )

        result["ok"] = all(s["ok"] for s in result["stages"])
        if result["warnings"]:
            result["status"] = "completed_with_warnings" if result["ok"] else "failed"
        else:
            result["status"] = "ok" if result["ok"] else "failed"
    except Exception as exc:
        result["fatal_error"] = f"{type(exc).__name__}: {exc}"
        result["status"] = "failed"
        result["ok"] = False
    finally:
        result["elapsed_s"] = round(time.time() - t_start, 2)
        shutil.rmtree(stage_dir, ignore_errors=True)

    if out_dir_path:
        _write_json(out_dir_path / "workflow_result.json", result)
        (out_dir_path / "workflow_report.md").write_text(
            workflow_result_markdown(result), encoding="utf-8"
        )
    return result


def workflow_result_markdown(result: dict[str, Any]) -> str:
    lines = [
        f"# PyRosettaNotebooks ncAA workflow — `{result.get('tag', '')}`",
        "",
        f"- **Status:** `{result.get('status')}`",
        f"- **OK:** `{result.get('ok')}`",
        f"- **Params:** `{result.get('params')}`",
        f"- **Template sequence:** `{result.get('template_sequence_1l')}`",
        f"- **ncAA positions:** `{result.get('ncaa_positions')}`",
        f"- **Elapsed:** {result.get('elapsed_s')} s",
        "",
        "## Stages",
        "",
        "| Stage | OK | Elapsed (s) | Warnings/Error |",
        "|---|---|---|---|",
    ]
    for s in result.get("stages", []):
        note = s.get("error") or "; ".join(s.get("warnings", [])) or "—"
        note = str(note).replace("|", "\\|")[:300]
        lines.append(
            f"| `{s['id']}` — {s['title']} | {s['ok']} | {s.get('elapsed_s', '')} | {note} |"
        )
    if result.get("fatal_error"):
        lines += ["", f"**Fatal error:** `{result['fatal_error']}`"]
    lines.append("")
    lines.append("## Stage details")
    lines.append("")
    for s in result.get("stages", []):
        lines.append(f"### `{s['id']}`")
        lines.append("")
        lines.append(f"Notebooks: {', '.join(s.get('notebooks', []))}")
        lines.append("")
        if s.get("error"):
            lines.append(f"Error: `{s['error']}`")
        else:
            lines.append("```json")
            lines.append(json.dumps(s.get("details", {}), indent=2, default=str)[:6000])
            lines.append("```")
        lines.append("")
    return "\n".join(lines) + "\n"


def discover_published_ncaa(params_root: Path | str) -> list[tuple[str, Path]]:
    root = Path(params_root).resolve()
    found: list[tuple[str, Path]] = []
    if not root.is_dir():
        return found
    for params in sorted(root.glob("*/*.params")):
        if params.is_file():
            found.append((read_params_tag(params), params))
    return found


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Support-all-residue PyRosettaNotebooks ncAA workflow"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    cat = sub.add_parser("catalog", help="Scan PyRosetta.notebooks and report ncAA coverage")
    cat.add_argument("--notebooks-repo", default=None, help="Path to PyRosetta.notebooks checkout")
    cat.add_argument("--out-json", default=None, help="Write catalog JSON to this path")
    cat.add_argument("--out-md", default=None, help="Write coverage Markdown report to this path")
    cat.add_argument("--quiet", action="store_true")

    runp = sub.add_parser("run", help="Run the residue-agnostic PyRosettaNotebooks workflow")
    runp.add_argument("--params", default=None, help="Path to ncAA .params file")
    runp.add_argument("--tag", default=None, help="3-letter ncAA residue tag (default: NAME in params)")
    runp.add_argument("--params-root", default=str(REPO_ROOT / "params" / "ncaa"),
                      help="Root containing <TAG>/<TAG>.params for --all-published")
    runp.add_argument("--all-published", action="store_true",
                      help="Run every params/ncaa/*/*.params in separate processes")
    runp.add_argument("--sequence", default="AAAAA",
                      help="Template sequence: 1-letter (AAAAA/AAXAA) or dash-separated (ALA-ALA-X-ALA-ALA)")
    runp.add_argument("--ncaa-index", type=int, default=3,
                      help="1-based position to mutate when template has no X/placeholder")
    runp.add_argument("--out-dir", default=None, help="Directory for workflow_result.json, report, PDBs")
    runp.add_argument("--with-cyclic", action="store_true",
                      help="Also run the optional head-to-tail cyclic closure smoke test")

    args = ap.parse_args(argv)

    if args.command == "catalog":
        repo = find_notebooks_repo(args.notebooks_repo)
        catalog = build_catalog(repo)
        md = catalog_markdown(catalog)
        if args.out_json:
            _write_json(Path(args.out_json), catalog)
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md, encoding="utf-8")
        if not args.quiet:
            print(
                json.dumps(
                    {
                        "notebooks_repo": catalog["notebooks_repo"],
                        "git_commit": catalog.get("git_commit"),
                        "scanned_notebooks": catalog["scanned_notebooks"],
                        "adaptation_counts": catalog["adaptation_counts"],
                        "notebooks_with_ncaa_or_custom_param_references":
                            catalog["notebooks_with_ncaa_or_custom_param_references"],
                    },
                    indent=2,
                )
            )
            if args.out_md:
                print(f"Wrote {args.out_md}")
            if args.out_json:
                print(f"Wrote {args.out_json}")
        return 0

    if args.command == "run":
        out_root = Path(args.out_dir).resolve() if args.out_dir else None
        if args.all_published:
            published = discover_published_ncaa(args.params_root)
            if not published:
                print(f"No published params found under {args.params_root}", file=sys.stderr)
                return 2
            if out_root is None:
                out_root = Path(tempfile.mkdtemp(prefix="ncaa_notebooks_all_"))
            out_root.mkdir(parents=True, exist_ok=True)
            summary = {"ok": True, "runs": [], "params_root": str(Path(args.params_root).resolve())}
            for tag, params_path in published:
                child_dir = out_root / tag
                cmd = [
                    sys.executable, str(Path(__file__).resolve()), "run",
                    "--params", str(params_path), "--tag", tag,
                    "--sequence", args.sequence, "--ncaa-index", str(args.ncaa_index),
                    "--out-dir", str(child_dir),
                ]
                if args.with_cyclic:
                    cmd.append("--with-cyclic")
                proc = subprocess.run(cmd, capture_output=True, text=True)
                res_file = child_dir / "workflow_result.json"
                if proc.returncode == 0 and res_file.is_file():
                    child = _load_json(res_file)
                    summary["runs"].append({
                        "tag": tag,
                        "params": str(params_path),
                        "ok": child.get("ok"),
                        "status": child.get("status"),
                        "warnings": child.get("warnings", []),
                        "out_dir": str(child_dir),
                        "result": str(res_file),
                    })
                    if not child.get("ok"):
                        summary["ok"] = False
                else:
                    summary["ok"] = False
                    summary["runs"].append({
                        "tag": tag,
                        "params": str(params_path),
                        "ok": False,
                        "status": "failed",
                        "error": (proc.stdout + "\n" + proc.stderr).strip()[-800:],
                        "out_dir": str(child_dir),
                    })
            _write_json(out_root / "all_published_summary.json", summary)
            print(json.dumps(summary, indent=2))
            return 0 if summary["ok"] else 1

        if not args.params:
            if not args.tag:
                print("Pass --params PATH or --all-published", file=sys.stderr)
                return 2
            guess = Path(args.params_root) / args.tag / f"{args.tag}.params"
            args.params = str(guess)
        result = run_workflow_single(
            args.params,
            tag=args.tag,
            out_dir=args.out_dir,
            sequence=args.sequence,
            ncaa_index=args.ncaa_index,
            with_cyclic=args.with_cyclic,
        )
        print(json.dumps({
            "tag": result.get("tag"),
            "ok": result.get("ok"),
            "status": result.get("status"),
            "warnings": result.get("warnings", []),
            "stages": [
                {"id": s["id"], "ok": s["ok"], "elapsed_s": s.get("elapsed_s"),
                 "error": s.get("error"), "warnings": s.get("warnings", [])}
                for s in result.get("stages", [])
            ],
            "out_dir": str(out_root) if out_root else None,
            "elapsed_s": result.get("elapsed_s"),
        }, indent=2))
        return 0 if result.get("ok") else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
