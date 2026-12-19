#!/usr/bin/env python3
"""
Standalone PyRosetta Protein–Peptide Docking & FlexPepDock Refinement Runner.

Borrows directly from established, published Rosetta / PyRosetta docking protocols:
  - PyRosetta Workshop #7 (`07.02-Docking-Moves-in-Rosetta.ipynb`) & Rosetta DockingProtocol:
      `setup_foldtree`, `RigidBodyPerturbMover`, `FaDockingSlideIntoContact`,
      `DockingProtocol` (`local_refine`, `dock_min`, `sc_min`, `rt_min`)
  - Official Rosetta Binding-Site Constraints (`SiteConstraint` / `CoordinateConstraint` via
    `ConstraintSetMover`, saved to `site_constraints.cst`)
  - Official Rosetta Pocket Placement (`StartFrom` from `protocols.ligand_docking`)
  - Rosetta `InterfaceAnalyzerMover` (`dG_separated`, `dSASA_int`, `packstat`,
    `interface_hbonds`, `delta_unsat_hbonds`, `n_interface_residues`)

Supports arbitrary ncAA `.params` (+ `PDB_ROTAMERS`), BOTH linear peptides AND
head-to-tail cyclic macrocycles (preserving cyclic `C(last)-N(first)` closure
geometry via `DeclareBond` + `PeptideCyclizeMover` + constrained interface
relaxation), and three docking modes:
  1. `site`        — Site-defined local docking at user-specified receptor
                     residue(s) or XYZ coordinates -> FlexPepDock refinement
  2. `global`      — Global receptor surface docking (Fibonacci sphere coverage
                     + SlideIntoContact + DockMCM) -> Top-K FlexPepDock refinement
  3. `refine_only` — Direct FlexPepDock refinement on an already-placed complex
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_peptide_bench import (  # noqa: E402
    _inspect_ncaa_residue,
    _stage_params_and_sidecars,
    inject_cyclic_conect,
    parse_sequence_spec,
)

STD_AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
ROSETTA_D_AA3 = {
    "DAL", "DAR", "DAN", "DAS", "DCY", "DGN", "DGL", "DHI", "DIL", "DLE",
    "DLY", "DME", "DPH", "DPR", "DSE", "DTH", "DTR", "DTY", "DVA",
}


def validate_pdb_ncaa_tags(pdb_path: Path, loaded_tags: str | set[str] | list[str] | None) -> None:
    """Fail fast if a peptide/complex PDB contains an ncAA tag that does not match loaded .params."""
    non_std: set[str] = set()
    for ln in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM  ", "HETATM")):
            rn = ln[17:20].strip().upper()
            if rn and rn not in STD_AA3 and rn not in ROSETTA_D_AA3 and rn not in ("HOH", "WAT", "ACE", "NME"):
                non_std.add(rn)
    if non_std:
        if isinstance(loaded_tags, str):
            expected_set = {loaded_tags.strip().upper()} if loaded_tags.strip() else set()
        elif loaded_tags:
            expected_set = {str(t).strip().upper() for t in loaded_tags if str(t).strip()}
        else:
            expected_set = set()
        mismatched = sorted(t for t in non_std if t not in expected_set)
        if mismatched:
            raise ValueError(
                f"Input PDB '{pdb_path.name}' contains non-canonical residue(s) {sorted(non_std)}, "
                f"but the selected .params only defines {sorted(expected_set) or ['none']}. "
                f"Select the matching ncAA parameter set(s) ({', '.join(sorted(non_std))}) and retry."
            )


def clean_receptor_pdb(
    src_pdb: Path,
    dst_pdb: Path,
    keep_chains: list[str] | None = None,
) -> dict:
    """Strip waters/HETATMs/altlocs from a receptor PDB so PyRosetta loads cleanly."""
    keep_set = {c.strip().upper() for c in keep_chains if c.strip()} if keep_chains else None
    out_lines: list[str] = []
    seen_chains: list[str] = []
    residues_by_chain: dict[str, list[tuple[int, str]]] = {}
    seen_res: set[tuple[str, int, str]] = set()

    for line in src_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break  # Use model 1 for multi-model NMR PDBs
        if not line.startswith("ATOM  "):
            continue
        altloc = line[16:17]
        if altloc not in (" ", "A", "1"):
            continue
        resname = line[17:20].strip().upper()
        if resname not in STD_AA3:
            continue
        chain = (line[21:22].strip() or "A").upper()
        if keep_set is not None and chain not in keep_set:
            continue
        if chain not in seen_chains:
            seen_chains.append(chain)
            residues_by_chain[chain] = []
        try:
            resseq = int(line[22:26].strip())
        except ValueError:
            continue
        icode = line[26:27].strip()
        rkey = (chain, resseq, icode)
        if rkey not in seen_res:
            seen_res.add(rkey)
            residues_by_chain[chain].append((resseq, resname))
        # Clear altloc to blank for clean Rosetta parsing
        out_lines.append(line[:16] + " " + line[17:])

    if not out_lines:
        raise ValueError(
            f"No standard protein ATOM records found in {src_pdb.name}"
            + (f" for chains {sorted(keep_set)}" if keep_set else "")
        )
    out_lines.append("END")
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "chains": seen_chains,
        "n_residues": sum(len(v) for v in residues_by_chain.values()),
        "residues_by_chain": residues_by_chain,
    }


def _fibonacci_sphere(n: int, rng: random.Random) -> list[np.ndarray]:
    """Generate n nearly uniform unit vectors on the unit sphere with random global rotation."""
    pts: list[np.ndarray] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    # Random orthogonal rotation matrix so repeated seeds cover distinct angles
    a, b, c = rng.uniform(0, 2 * math.pi), rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi)
    rz1 = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz2 = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    rot = rz1 @ ry @ rz2
    for i in range(max(1, n)):
        y = 1.0 - (2.0 * (i + 0.5) / max(1, n))
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        v = np.array([math.cos(theta) * r, y, math.sin(theta) * r], dtype=float)
        pts.append(rot @ v)
    return pts


def _random_rotation_matrix(rng: random.Random) -> np.ndarray:
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    q0 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    q1 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    q2 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    q3 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    return np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)],
    ], dtype=float)


def _pose_ca_coords(pose, start_res: int, end_res: int) -> np.ndarray:
    pts = []
    for i in range(start_res, end_res + 1):
        rsd = pose.residue(i)
        v = rsd.xyz("CA") if rsd.has("CA") else rsd.xyz(1)
        pts.append([float(v.x), float(v.y), float(v.z)])
    return np.array(pts, dtype=float)


def _transform_residue_range(pose, start_res: int, end_res: int, rot: np.ndarray, target_com: np.ndarray) -> None:
    from pyrosetta.rosetta.numeric import xyzVector_double_t

    com = _pose_ca_coords(pose, start_res, end_res).mean(axis=0)
    for i in range(start_res, end_res + 1):
        rsd = pose.residue(i)
        for a in range(1, rsd.natoms() + 1):
            v = rsd.xyz(a)
            p = np.array([float(v.x), float(v.y), float(v.z)], dtype=float)
            p_new = (rot @ (p - com)) + target_com
            rsd.set_xyz(a, xyzVector_double_t(float(p_new[0]), float(p_new[1]), float(p_new[2])))


def _parse_site_residues(
    spec: str, pose, rec_end: int
) -> tuple[np.ndarray, list[dict], list[str]]:
    """Resolve user-provided PDB residue numbers (e.g. '191,241,244' or 'A:191,A:241') to a 3D center.

    Matches strictly against PDB numbering (never silently renumbering into unrelated pose indices).
    Returns (site_center_xyz, matched_records, unmatched_tokens).
    """
    pdb_info = pose.pdb_info()
    coords: list[list[float]] = []
    matched_records: list[dict] = []
    unmatched_tokens: list[str] = []
    seen_pose_idx: set[int] = set()
    tokens = [t.strip() for t in re.split(r"[,\s;]+", spec.strip()) if t.strip()]
    for tok in tokens:
        if ":" in tok:
            ch, num_s = tok.split(":", 1)
            ch = ch.strip().upper()
            num = int(num_s.strip())
        else:
            ch = None
            num = int(tok)
        matched = False
        for i in range(1, rec_end + 1):
            if pdb_info.number(i) == num and (ch is None or pdb_info.chain(i).upper() == ch):
                if i not in seen_pose_idx:
                    seen_pose_idx.add(i)
                    rsd = pose.residue(i)
                    v = rsd.xyz("CA") if rsd.has("CA") else rsd.xyz(1)
                    coords.append([float(v.x), float(v.y), float(v.z)])
                    matched_records.append({
                        "pose_idx": i,
                        "chain": pdb_info.chain(i).upper(),
                        "pdb_num": int(pdb_info.number(i)),
                        "resname": rsd.name3().strip(),
                    })
                matched = True
        if not matched:
            unmatched_tokens.append(tok)
    if not coords:
        # Report actual receptor PDB residue ranges to help the user immediately
        ranges: dict[str, list[int]] = {}
        for i in range(1, rec_end + 1):
            c = pdb_info.chain(i).upper()
            ranges.setdefault(c, []).append(int(pdb_info.number(i)))
        range_str = ", ".join(f"{c}:{min(v)}..{max(v)}" for c, v in ranges.items())
        raise ValueError(
            f"None of the binding-site residues '{spec}' matched receptor PDB numbering "
            f"(available ranges: {range_str})."
        )
    return np.array(coords, dtype=float).mean(axis=0), matched_records, unmatched_tokens


def _write_site_constraints_file(
    cst_path: Path,
    resolved_site_records: list[dict],
    pep_chain_id: str,
    site_center: np.ndarray,
    site_radius: float,
    pose,
    pep_start: int,
    pep_end: int,
) -> str:
    """Write a standard Rosetta .cst file using official SiteConstraint (or CoordinateConstraint for XYZ)."""
    lines: list[str] = []
    if resolved_site_records:
        for r in resolved_site_records:
            lines.append(
                f"SiteConstraint CA {r['pdb_num']}{r['chain']} {pep_chain_id} "
                f"FLAT_HARMONIC 0.0 1.0 {site_radius:.2f}"
            )
    else:
        pdb_info = pose.pdb_info()
        pep_mid = (pep_start + pep_end) // 2
        pep_mid_num = int(pdb_info.number(pep_mid))
        rec1_num = int(pdb_info.number(1))
        rec1_ch = pdb_info.chain(1).upper()
        lines.append(
            f"CoordinateConstraint CA {pep_mid_num}{pep_chain_id} CA {rec1_num}{rec1_ch} "
            f"{site_center[0]:.3f} {site_center[1]:.3f} {site_center[2]:.3f} "
            f"FLAT_HARMONIC 0.0 1.0 {site_radius:.2f}"
        )
    text = "\n".join(lines) + "\n"
    cst_path.write_text(text, encoding="utf-8")
    return text


def _min_ca_dist_to_residues(pose, pep_start: int, pep_end: int, rec_indices: list[int]) -> float | None:
    """Minimum CA-CA distance (A) from any peptide residue to the specified binding-site receptor residues."""
    if not rec_indices:
        return None
    best = float("inf")
    for pi in range(pep_start, pep_end + 1):
        p_rsd = pose.residue(pi)
        pv = p_rsd.xyz("CA") if p_rsd.has("CA") else p_rsd.xyz(1)
        for ri in rec_indices:
            r_rsd = pose.residue(ri)
            rv = r_rsd.xyz("CA") if r_rsd.has("CA") else r_rsd.xyz(1)
            d = float(pv.distance(rv))
            if d < best:
                best = d
    return round(best, 2) if best < float("inf") else None


def _min_heavy_dist_to_residues(pose, pep_start: int, pep_end: int, rec_indices: list[int]) -> float | None:
    """Minimum heavy-atom distance (Å) between peptide chain and specified receptor residues."""
    if not rec_indices:
        return None
    p_pts = []
    for i in range(pep_start, pep_end + 1):
        rsd = pose.residue(i)
        for a in range(1, rsd.nheavyatoms() + 1):
            v = rsd.xyz(a)
            p_pts.append([float(v.x), float(v.y), float(v.z)])
    r_pts = []
    for i in rec_indices:
        rsd = pose.residue(i)
        for a in range(1, rsd.nheavyatoms() + 1):
            v = rsd.xyz(a)
            r_pts.append([float(v.x), float(v.y), float(v.z)])
    if not p_pts or not r_pts:
        return None
    pa = np.array(p_pts, dtype=float)
    ra = np.array(r_pts, dtype=float)
    d2 = np.sum((pa[:, None, :] - ra[None, :, :]) ** 2, axis=2)
    return round(float(np.sqrt(d2.min())), 2)


def _build_demo_receptor(pyrosetta, sf):
    """Build a compact, clean 36-residue antiparallel 2-helix hairpin receptor for fast testing."""
    from pyrosetta.rosetta.protocols.relax import FastRelax

    # Classic amphipathic 2-helix hairpin with a hydrophobic binding groove
    seq = "DWLKAFYDKVAEKLKEAFGGGELAAKLEKAFYDWLK"
    pose = pyrosetta.pose_from_sequence(seq)
    for i in range(1, 17):
        pose.set_phi(i, -57.0); pose.set_psi(i, -47.0); pose.set_omega(i, 180.0)
    # Turn at 17..20
    turn_angles = [(-60.0, -30.0), (-90.0, 0.0), (80.0, 0.0), (-80.0, 140.0)]
    for idx, (phi, psi) in enumerate(turn_angles, start=17):
        pose.set_phi(idx, phi); pose.set_psi(idx, psi); pose.set_omega(idx, 180.0)
    for i in range(21, pose.total_residue() + 1):
        pose.set_phi(i, -57.0); pose.set_psi(i, -47.0); pose.set_omega(i, 180.0)
    FastRelax(sf, 1).apply(pose)
    pdb_info = pyrosetta.rosetta.core.pose.PDBInfo(pose)
    for i in range(1, pose.total_residue() + 1):
        pdb_info.set_resinfo(i, "A", i)
    pose.pdb_info(pdb_info)
    return pose


def _analyze_interface(pose, sf, jump_id: int) -> dict:
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

    iam = InterfaceAnalyzerMover(jump_id, False, sf, True, False, True)
    iam.apply(pose)
    dg = float(iam.get_separated_interface_energy())
    dsasa = float(iam.get_interface_delta_sasa())
    packstat = float(iam.get_interface_packstat())
    n_if_res = int(iam.get_num_interface_residues())
    unsat = int(iam.get_interface_delta_hbond_unsat())
    all_data = iam.get_all_data()
    hbonds = int(getattr(all_data, "interface_hbonds", 0))
    dg_per_100 = round((dg / dsasa) * 100.0, 3) if dsasa > 1.0 else 0.0
    return {
        "dG_separated": round(dg, 3),
        "dSASA_int": round(dsasa, 1),
        "dG_per_100_dSASA": dg_per_100,
        "packstat": round(packstat, 3),
        "interface_hbonds": hbonds,
        "delta_unsat_hbonds": unsat,
        "n_interface_residues": n_if_res,
    }


def _reclose_cyclic_peptide_in_complex(pose, pep_start: int, pep_end: int, sf_cyc, jump_id: int) -> None:
    """Re-apply cyclic head-to-tail bond + constrained interface FastRelax on cyclic peptide chain."""
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.select.residue_selector import (
        ChainSelector,
        NeighborhoodResidueSelector,
    )
    from pyrosetta.rosetta.protocols.cyclic_peptide import PeptideCyclizeMover
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.protocols.simple_moves import DeclareBond

    db = DeclareBond()
    db.set(pep_end, "C", pep_start, "N", False)
    db.apply(pose)

    pep_chain = pose.pdb_info().chain(pep_start)
    pcm = PeptideCyclizeMover()
    pcm.set_selector(ChainSelector(pep_chain))
    pcm.apply(pose)

    # Relax peptide backbone/sidechains + rigid-body jump + receptor interface sidechains
    # while keeping receptor backbone fixed (fast & physically sound).
    mm = MoveMap()
    mm.set_bb(False)
    mm.set_chi(False)
    mm.set_jump(jump_id, True)
    for i in range(pep_start, pep_end + 1):
        mm.set_bb(i, True)
        mm.set_chi(i, True)
    nbr_sel = NeighborhoodResidueSelector(ChainSelector(pep_chain), 8.0, False)
    nbr_vec = nbr_sel.apply(pose)
    for i in range(1, pose.total_residue() + 1):
        if nbr_vec[i]:
            mm.set_chi(i, True)

    fr = FastRelax(sf_cyc, 1)
    fr.set_movemap(mm)
    fr.apply(pose)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run PyRosetta Protein–Peptide Docking & FlexPepDock.")
    ap.add_argument("--receptor-pdb", default=None, help="Path to receptor PDB file")
    ap.add_argument("--demo-receptor", action="store_true", help="Use built-in 36-res 2-helix demo receptor")
    ap.add_argument("--receptor-chains", default="", help="Comma-separated receptor chains (default: all protein chains)")
    ap.add_argument("--complex-pdb", default=None, help="Optional pre-assembled complex PDB (receptor + peptide)")
    ap.add_argument("--peptide-chain", default="P", help="Peptide chain ID (default: P, or last chain for --complex-pdb)")
    ap.add_argument("--peptide-pdb", default=None, help="Path to pre-built peptide PDB (e.g. from Step 2)")
    ap.add_argument("--peptide-sequence", default=None, help="Build peptide from sequence (e.g. ALA-GLY-3YM-GLY-ALA)")
    ap.add_argument("--peptide-topology", choices=["linear", "cyclic"], default="linear")
    ap.add_argument("--params", default=None, help="Optional primary ncAA .params file")
    ap.add_argument("--rotamers", default=None, help="Optional primary PDB_ROTAMERS file")
    ap.add_argument("--tag", default=None, help="Primary 3-char ncAA residue code (IO_STRING)")
    ap.add_argument("--extra-params", action="append", default=[], help="Additional ncAA .params path(s) for multi-ncAA peptides (repeatable)")
    ap.add_argument("--extra-rotamers", action="append", default=[], help="Additional PDB_ROTAMERS path(s) (repeatable)")
    ap.add_argument("--extra-tag", action="append", default=[], help="Additional 3-char ncAA tag(s) (repeatable)")
    ap.add_argument("--dock-mode", choices=["site", "global", "refine_only"], default="site")
    ap.add_argument("--site-residues", default="", help="Binding-site receptor PDB residue numbers (e.g. '191,241,244' or 'A:191,A:241')")
    ap.add_argument("--site-xyz", default="", help="Optional binding-site 3D coordinates 'x,y,z'")
    ap.add_argument("--site-radius", type=float, default=8.0, help="Rosetta SiteConstraint FLAT_HARMONIC distance cutoff (A)")
    ap.add_argument("--n-global", type=int, default=12, help="Global surface orientations sampled in global mode")
    ap.add_argument("--n-decoys", type=int, default=4, help="Number of local docking / FlexPepDock refinement decoys")
    ap.add_argument("--top-k-refine", type=int, default=3, help="Top global candidates promoted to FlexPepDock")
    ap.add_argument("--rot-sigma", type=float, default=180.0, help="RigidBodyPerturb rotation sigma (deg; 180 = full orientational sampling in pocket)")
    ap.add_argument("--trans-sigma", type=float, default=2.5, help="RigidBodyPerturb translation sigma (A) around StartFrom pocket center")
    ap.add_argument("--pocket-offset", type=float, default=6.5, help="Deprecated compatibility arg (ignored; Rosetta StartFrom places peptide directly at pocket)")
    ap.add_argument("--surface-offset", type=float, default=7.5, help="Initial peptide COM offset beyond receptor radius in global mode (A)")
    ap.add_argument("--skip-dockmcm", action="store_true", help="Run fast rigid-body SlideIntoContact without DockMCM high-res packing")
    ap.add_argument("--run-flexpepdock", action="store_true", default=False, help="Optionally chain FlexPepDock inside docking script")
    ap.add_argument("--no-flexpepdock", action="store_true", help="Rigid-body Docking only (use Step 4 run_flexpepdock.py for FlexPepDock)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True, help="Output directory")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    do_fpd = args.run_flexpepdock and (not args.no_flexpepdock)

    stage_dir = Path(tempfile.mkdtemp(prefix="ncaa_dock_"))
    try:
        extra_opts = ["-mute all", "-ignore_unrecognized_res", "-ignore_zero_occupancy false", "-ex1", "-ex2", "-use_input_sc"]
        staged_params_list: list[Path] = []
        loaded_tags_set: set[str] = set()
        if args.tag:
            loaded_tags_set.add(args.tag.strip().upper())
        for et in args.extra_tag or []:
            if et.strip():
                loaded_tags_set.add(et.strip().upper())
        if args.params:
            st = _stage_params_and_sidecars(
                Path(args.params).resolve(),
                stage_dir,
                Path(args.rotamers).resolve() if args.rotamers else None,
            )
            staged_params_list.append(st["params"])
        for idx_x, ep in enumerate(args.extra_params or []):
            ep_p = Path(ep.split("=", 1)[-1]).resolve()
            er_p = Path(args.extra_rotamers[idx_x].split("=", 1)[-1]).resolve() if idx_x < len(args.extra_rotamers or []) else None
            if ep_p.is_file():
                st_x = _stage_params_and_sidecars(ep_p, stage_dir, er_p)
                staged_params_list.append(st_x["params"])
                loaded_tags_set.add(ep_p.stem.strip().upper()[:3])
        if staged_params_list:
            extra_opts.append("-extra_res_fa " + " ".join(str(p) for p in staged_params_list))
        if do_fpd:
            extra_opts.append("-pep_refine")

        import pyrosetta
        from pyrosetta.rosetta.core.pose import (
            remove_lower_terminus_type_from_pose_residue,
            remove_upper_terminus_type_from_pose_residue,
        )
        from pyrosetta.rosetta.core.scoring import ScoreType
        from pyrosetta.rosetta.numeric import xyzVector_double_t
        from pyrosetta.rosetta.protocols.constraint_movers import ConstraintSetMover
        from pyrosetta.rosetta.protocols.cyclic_peptide import PeptideCyclizeMover
        from pyrosetta.rosetta.protocols.docking import (
            DockingProtocol,
            DockMinMover,
            FaDockingSlideIntoContact,
            setup_foldtree,
        )
        from pyrosetta.rosetta.protocols.flexpep_docking import FlexPepDockingProtocol
        from pyrosetta.rosetta.protocols.ligand_docking import (
            StartFrom,
        )
        from pyrosetta.rosetta.protocols.relax import FastRelax
        from pyrosetta.rosetta.protocols.rigid import RigidBodyPerturbMover
        from pyrosetta.rosetta.protocols.simple_moves import DeclareBond, MutateResidue
        from pyrosetta.rosetta.utility import vector1_int

        pyrosetta.init(extra_options=" ".join(extra_opts))
        sf = pyrosetta.get_fa_scorefxn()
        sf_cyc = sf.clone()
        sf_cyc.set_weight(ScoreType.atom_pair_constraint, 1.0)
        sf_cyc.set_weight(ScoreType.angle_constraint, 1.0)
        sf_cyc.set_weight(ScoreType.dihedral_constraint, 1.0)

        rng = random.Random(args.seed)

        # --- 1. Assemble or load the Receptor + Peptide Complex ---
        rec_chains_list: list[str] = []
        pep_chain_id = args.peptide_chain.strip().upper()[:1] or "P"

        if args.complex_pdb:
            cpath = Path(args.complex_pdb).resolve()
            validate_pdb_ncaa_tags(cpath, loaded_tags_set)
            complex_pose = pyrosetta.pose_from_pdb(str(cpath))
            pdb_info = complex_pose.pdb_info()
            for i in range(1, complex_pose.total_residue()):
                if pdb_info.chain(i) != pdb_info.chain(i + 1):
                    complex_pose.conformation().insert_chain_ending(i)
            chain_order: list[str] = []
            for i in range(1, complex_pose.total_residue() + 1):
                ch = pdb_info.chain(i).upper()
                if ch not in chain_order:
                    chain_order.append(ch)
            if len(chain_order) < 2:
                raise ValueError("Complex PDB must contain at least 2 chains (receptor + peptide).")
            pep_chain_id = args.peptide_chain.strip().upper() if args.peptide_chain.strip().upper() in chain_order else chain_order[-1]
            rec_chains_list = [c for c in chain_order if c != pep_chain_id]
            pep_indices = [i for i in range(1, complex_pose.total_residue() + 1) if pdb_info.chain(i).upper() == pep_chain_id]
            pep_start, pep_end = min(pep_indices), max(pep_indices)
            rec_end = pep_start - 1
            if rec_end < 1:
                raise ValueError("In --complex-pdb, receptor chain(s) must appear before the peptide chain.")
        else:
            # Load or build receptor
            if args.demo_receptor:
                rec_pose = _build_demo_receptor(pyrosetta, sf)
                rec_chains_list = ["A"]
            elif args.receptor_pdb:
                req_ch = [c.strip() for c in args.receptor_chains.split(",") if c.strip()] or None
                clean_rec_path = stage_dir / "receptor_clean.pdb"
                rec_meta = clean_receptor_pdb(Path(args.receptor_pdb).resolve(), clean_rec_path, req_ch)
                rec_pose = pyrosetta.pose_from_pdb(str(clean_rec_path))
                rec_chains_list = rec_meta["chains"]
                shutil.copy2(clean_rec_path, out_dir / "receptor_clean.pdb")
            else:
                raise ValueError("Provide --receptor-pdb, --demo-receptor, or --complex-pdb.")

            # Pick a peptide chain ID distinct from all receptor chains
            if pep_chain_id in rec_chains_list:
                for cand in "PBCDEFGHIJKLMNOQRSTUVWXYZA":
                    if cand not in rec_chains_list:
                        pep_chain_id = cand
                        break

            # Load or build peptide
            if args.peptide_pdb:
                ppath = Path(args.peptide_pdb).resolve()
                validate_pdb_ncaa_tags(ppath, loaded_tags_set)
                pep_pose = pyrosetta.pose_from_pdb(str(ppath))
                if args.peptide_topology == "cyclic":
                    n_p = pep_pose.total_residue()
                    if pep_pose.residue(1).is_lower_terminus():
                        remove_lower_terminus_type_from_pose_residue(pep_pose, 1)
                    if pep_pose.residue(n_p).is_upper_terminus():
                        remove_upper_terminus_type_from_pose_residue(pep_pose, n_p)
                    db0 = DeclareBond(); db0.set(n_p, "C", 1, "N", False); db0.apply(pep_pose)
            elif args.peptide_sequence:
                tag_str = (args.tag or "X01").strip().upper()
                tmpl, ncaa_pos = parse_sequence_spec(args.peptide_sequence, tag_str)
                pep_pose = pyrosetta.pose_from_sequence(tmpl)
                if args.params and args.tag:
                    for pos in ncaa_pos:
                        MutateResidue(pos, tag_str).apply(pep_pose)
                if args.peptide_topology == "cyclic":
                    n_p = pep_pose.total_residue()
                    remove_lower_terminus_type_from_pose_residue(pep_pose, 1)
                    remove_upper_terminus_type_from_pose_residue(pep_pose, n_p)
                    db0 = DeclareBond(); db0.set(n_p, "C", 1, "N", False); db0.apply(pep_pose)
                    PeptideCyclizeMover().apply(pep_pose)
                    FastRelax(sf_cyc, 1).apply(pep_pose)
            else:
                raise ValueError("Provide --peptide-pdb or --peptide-sequence.")

            rec_end = rec_pose.total_residue()
            pep_n = pep_pose.total_residue()
            complex_pose = rec_pose.clone()
            complex_pose.append_pose_by_jump(pep_pose, 1)
            pep_start = rec_end + 1
            pep_end = rec_end + pep_n

            # Preserve receptor PDB chain/numbering and assign clean peptide chain ID
            new_info = pyrosetta.rosetta.core.pose.PDBInfo(complex_pose)
            rec_info = rec_pose.pdb_info()
            for i in range(1, rec_end + 1):
                new_info.set_resinfo(i, rec_info.chain(i), rec_info.number(i))
            for idx, i in enumerate(range(pep_start, pep_end + 1), start=1):
                new_info.set_resinfo(i, pep_chain_id, idx)
            complex_pose.pdb_info(new_info)

        if args.peptide_topology == "cyclic":
            db = DeclareBond()
            db.set(pep_end, "C", pep_start, "N", False)
            db.apply(complex_pose)

        rec_chain_str = "".join(rec_chains_list)
        partners_str = f"{rec_chain_str}_{pep_chain_id}"
        jump_id = complex_pose.num_jump()  # Jump connecting receptor to appended peptide chain
        jumps = vector1_int()
        jumps.append(jump_id)
        setup_foldtree(complex_pose, partners_str, jumps)
        jump_id = jumps[1]

        rec_ca = _pose_ca_coords(complex_pose, 1, rec_end)
        rec_com = rec_ca.mean(axis=0)
        rec_radius = float(np.linalg.norm(rec_ca - rec_com, axis=1).max()) if len(rec_ca) else 15.0

        print(
            f"[dock] partners={partners_str} rec_res={rec_end} pep_res={pep_end - pep_start + 1} "
            f"topology={args.peptide_topology} mode={args.dock_mode} flexpepdock={do_fpd}",
            flush=True,
        )

        # Configure FlexPepDockingProtocol (official -pep_refine) if requested
        fpd_mover = FlexPepDockingProtocol() if do_fpd else None
        dock_sf = sf_cyc if args.peptide_topology == "cyclic" else sf

        def _refine_and_score(p_in, stage_label: str, idx_num: int) -> dict:
            p = p_in.clone()
            if fpd_mover is not None:
                fpd_mover.apply(p)
                if args.peptide_topology == "cyclic":
                    _reclose_cyclic_peptide_in_complex(p, pep_start, pep_end, sf_cyc, jump_id)
            elif args.peptide_topology == "cyclic":
                _reclose_cyclic_peptide_in_complex(p, pep_start, pep_end, sf_cyc, jump_id)

            # Ensure foldtree is clean before InterfaceAnalyzerMover
            j_tmp = vector1_int(); j_tmp.append(jump_id)
            setup_foldtree(p, partners_str, j_tmp)
            tot = float(sf(p))
            iface = _analyze_interface(p, sf, j_tmp[1])
            cyc_d = (
                round(float(p.residue(pep_end).xyz("C").distance(p.residue(pep_start).xyz("N"))), 3)
                if args.peptide_topology == "cyclic" else None
            )
            print(
                f"  [{stage_label} #{idx_num}] dG={iface['dG_separated']:7.2f} REU  "
                f"dSASA={iface['dSASA_int']:6.1f} A^2  hb={iface['interface_hbonds']}  "
                f"total={tot:7.2f}"
                + (f"  cyc_CN={cyc_d:.3f}A" if cyc_d is not None else "")
                + f"  ({time.time() - t_start:.1f}s)",
                flush=True,
            )
            return {
                "model_id": idx_num,
                "stage": stage_label,
                "total_score": round(tot, 3),
                **iface,
                "cyclic_bond_C_N_A": cyc_d,
                "pose": p,
            }

        # --- 2. Execute Selected Docking Mode ---
        candidates: list[dict] = []
        global_screen_rows: list[dict] = []
        site_center_out: list[float] | None = None
        site_radius_out: float | None = None
        resolved_site_records: list[dict] = []
        unmatched_site_tokens: list[str] = []

        if args.dock_mode == "global":
            n_glob = max(2, int(args.n_global))
            directions = _fibonacci_sphere(n_glob, rng)
            print(f"[dock] Global surface scan: {n_glob} orientations around receptor (R={rec_radius:.1f} A)...", flush=True)
            glob_poses: list[dict] = []
            for k, uvec in enumerate(directions, start=1):
                p = complex_pose.clone()
                target_com = rec_com + uvec * (rec_radius + float(args.surface_offset))
                _transform_residue_range(p, pep_start, pep_end, _random_rotation_matrix(rng), target_com)
                j_tmp = vector1_int(); j_tmp.append(jump_id)
                setup_foldtree(p, partners_str, j_tmp)
                FaDockingSlideIntoContact(j_tmp[1]).apply(p)
                if not args.skip_dockmcm:
                    dp = DockingProtocol(j_tmp, False, True)
                    dp.set_highres_scorefxn(dock_sf)
                    dp.set_dock_min(True)
                    dp.set_sc_min(True)
                    dp.set_rt_min(True)
                    dp.apply(p)
                if args.peptide_topology == "cyclic":
                    db = DeclareBond(); db.set(pep_end, "C", pep_start, "N", False); db.apply(p)
                iface = _analyze_interface(p, sf, j_tmp[1])
                tot = float(sf(p))
                glob_poses.append({"global_idx": k, "total_score": round(tot, 3), **iface, "pose": p})
                global_screen_rows.append({"global_idx": k, "total_score": round(tot, 3), **iface})
                print(
                    f"  [global {k:2d}/{n_glob}] dG={iface['dG_separated']:7.2f} REU  "
                    f"dSASA={iface['dSASA_int']:6.1f} A^2  total={tot:7.2f}  ({time.time() - t_start:.1f}s)",
                    flush=True,
                )

            glob_poses.sort(key=lambda r: (r["dG_separated"], r["total_score"]))
            top_k = max(1, min(int(args.top_k_refine), len(glob_poses)))
            if do_fpd:
                print(f"[dock] Promoting top {top_k} global poses to FlexPepDock...", flush=True)
                for rank, item in enumerate(glob_poses[:top_k], start=1):
                    candidates.append(_refine_and_score(item["pose"], "global+flexpepdock", rank))
            else:
                for rank, item in enumerate(glob_poses[:top_k], start=1):
                    p_sel = item["pose"]
                    cyc_d = (
                        round(float(p_sel.residue(pep_end).xyz("C").distance(p_sel.residue(pep_start).xyz("N"))), 3)
                        if args.peptide_topology == "cyclic" else None
                    )
                    candidates.append({
                        "model_id": item["global_idx"],
                        "stage": "global_dock",
                        "total_score": item["total_score"],
                        **{k: v for k, v in item.items() if k not in ("pose", "global_idx", "total_score")},
                        "cyclic_bond_C_N_A": cyc_d,
                        "pose": p_sel,
                    })

        elif args.dock_mode == "site":
            site_radius = max(3.5, float(args.site_radius))
            site_radius_out = round(site_radius, 2)

            # 1. Resolve binding-site PDB residues (strict PDB numbering; never silently renumbers)
            if args.site_xyz.strip():
                xyz_parts = [float(x) for x in re.split(r"[,\s]+", args.site_xyz.strip()) if x]
                if len(xyz_parts) != 3:
                    raise ValueError("--site-xyz must have exactly 3 numbers (x,y,z).")
                site_center = np.array(xyz_parts, dtype=float)
            elif args.site_residues.strip():
                site_center, resolved_site_records, unmatched_site_tokens = _parse_site_residues(
                    args.site_residues, complex_pose, rec_end
                )
                matched_str = ", ".join(
                    f"{r['chain']}:{r['pdb_num']}({r['resname']})" for r in resolved_site_records
                )
                print(f"[dock] Resolved binding-site PDB residues: {matched_str}", flush=True)
                if unmatched_site_tokens:
                    print(
                        f"[dock] WARNING: site residue token(s) not found in receptor PDB: {unmatched_site_tokens}",
                        flush=True,
                    )
            else:
                if args.complex_pdb:
                    site_center = _pose_ca_coords(complex_pose, pep_start, pep_end).mean(axis=0)
                else:
                    mid = max(1, rec_end // 2)
                    v = complex_pose.residue(mid).xyz("CA")
                    site_center = np.array([float(v.x), float(v.y), float(v.z)], dtype=float)
                    resolved_site_records = [{
                        "pose_idx": mid,
                        "chain": complex_pose.pdb_info().chain(mid).upper(),
                        "pdb_num": int(complex_pose.pdb_info().number(mid)),
                        "resname": complex_pose.residue(mid).name3().strip(),
                    }]

            site_center_out = [round(float(x), 3) for x in site_center]
            site_pose_indices = [r["pose_idx"] for r in resolved_site_records]

            # 2. Write standard Rosetta SiteConstraint / CoordinateConstraint .cst file
            cst_path = out_dir / "site_constraints.cst"
            cst_text = _write_site_constraints_file(
                cst_path,
                resolved_site_records,
                pep_chain_id,
                site_center,
                site_radius,
                complex_pose,
                pep_start,
                pep_end,
            )

            # 3. Official Rosetta StartFrom mover to position peptide chain directly at pocket center
            start_from = StartFrom()
            start_from.chain(pep_chain_id)
            start_from.add_coords(
                xyzVector_double_t(float(site_center[0]), float(site_center[1]), float(site_center[2]))
            )

            # Official Rosetta high-res docking score function with SiteConstraint weight active
            # (Rosetta evaluates SiteConstraint via ScoreType.atom_pair_constraint; CoordinateConstraint via coordinate_constraint)
            sf_site = dock_sf.clone()
            sf_site.set_weight(ScoreType.atom_pair_constraint, 5.0)
            if not resolved_site_records:
                sf_site.set_weight(ScoreType.coordinate_constraint, 5.0)

            n_dec = max(1, int(args.n_decoys))
            print(
                f"[dock] Official PyRosetta Site-Constrained DockingProtocol at "
                f"({site_center[0]:.1f}, {site_center[1]:.1f}, {site_center[2]:.1f}) "
                f"SiteConstraint cutoff={site_radius:.1f} A | {n_dec} decoys...",
                flush=True,
            )
            print(f"[dock] Loaded {cst_path.name}:\n{cst_text.strip()}", flush=True)

            for k in range(1, n_dec + 1):
                p = complex_pose.clone()
                j_tmp = vector1_int(); j_tmp.append(jump_id)
                setup_foldtree(p, partners_str, j_tmp)
                jid = j_tmp[1]

                # Native Rosetta pocket placement + orientational/translational perturbation
                if not args.complex_pdb:
                    start_from.apply(p)
                if float(args.rot_sigma) > 0.0 or float(args.trans_sigma) > 0.0:
                    RigidBodyPerturbMover(jid, float(args.rot_sigma), float(args.trans_sigma)).apply(p)

                # Apply official Rosetta SiteConstraint .cst via ConstraintSetMover
                csm = ConstraintSetMover()
                csm.constraint_file(str(cst_path))
                csm.apply(p)

                # Official Rosetta DockingProtocol (full-atom local_refine + dock_min + sc_min + rt_min)
                if not args.skip_dockmcm:
                    dp = DockingProtocol(j_tmp, False, True)
                    dp.set_highres_scorefxn(sf_site)
                    dp.set_dock_min(True)
                    dp.set_sc_min(True)
                    dp.set_rt_min(True)
                    dp.apply(p)
                else:
                    DockMinMover(j_tmp, sf_site).apply(p)

                # Clear temporary SiteConstraint before pure physical InterfaceAnalyzerMover scoring
                p.remove_constraints()

                if do_fpd:
                    cand = _refine_and_score(p, "site+flexpepdock", k)
                    pep_com_f = _pose_ca_coords(cand["pose"], pep_start, pep_end).mean(axis=0)
                    s_dist = round(float(np.linalg.norm(pep_com_f - site_center)), 2)
                    min_ca_dist = _min_ca_dist_to_residues(cand["pose"], pep_start, pep_end, site_pose_indices)
                    min_r_dist = _min_heavy_dist_to_residues(cand["pose"], pep_start, pep_end, site_pose_indices)
                    check_d = min_ca_dist if min_ca_dist is not None else s_dist
                    cand["site_dist_A"] = s_dist
                    cand["min_site_ca_dist_A"] = min_ca_dist
                    cand["min_site_res_dist_A"] = min_r_dist
                    cand["in_pocket"] = bool(check_d <= (site_radius + 1.5) and cand["dSASA_int"] >= 50.0)
                    candidates.append(cand)
                else:
                    if args.peptide_topology == "cyclic":
                        db = DeclareBond(); db.set(pep_end, "C", pep_start, "N", False); db.apply(p)
                    j_score = vector1_int(); j_score.append(jid)
                    setup_foldtree(p, partners_str, j_score)
                    tot = float(sf(p))
                    iface = _analyze_interface(p, sf, j_score[1])
                    cyc_d = (
                        round(float(p.residue(pep_end).xyz("C").distance(p.residue(pep_start).xyz("N"))), 3)
                        if args.peptide_topology == "cyclic" else None
                    )
                    pep_com_f = _pose_ca_coords(p, pep_start, pep_end).mean(axis=0)
                    s_dist = round(float(np.linalg.norm(pep_com_f - site_center)), 2)
                    min_ca_dist = _min_ca_dist_to_residues(p, pep_start, pep_end, site_pose_indices)
                    min_r_dist = _min_heavy_dist_to_residues(p, pep_start, pep_end, site_pose_indices)
                    check_d = min_ca_dist if min_ca_dist is not None else s_dist
                    in_pock = bool(check_d <= (site_radius + 1.5) and iface["dSASA_int"] >= 50.0)
                    print(
                        f"  [site_dock #{k}] dG={iface['dG_separated']:7.2f} REU  "
                        f"dSASA={iface['dSASA_int']:6.1f} A^2  hb={iface['interface_hbonds']}  "
                        f"min_site_CA={check_d:.2f}A  com_dist={s_dist:.2f}A  in_pocket={in_pock}  "
                        f"total={tot:7.2f}" + (f"  cyc_CN={cyc_d:.3f}A" if cyc_d is not None else "")
                        + f"  ({time.time() - t_start:.1f}s)",
                        flush=True,
                    )
                    candidates.append({
                        "model_id": k,
                        "stage": "site_dock",
                        "total_score": round(tot, 3),
                        **iface,
                        "site_dist_A": s_dist,
                        "min_site_ca_dist_A": min_ca_dist,
                        "min_site_res_dist_A": min_r_dist,
                        "in_pocket": in_pock,
                        "cyclic_bond_C_N_A": cyc_d,
                        "pose": p,
                    })

        else:  # refine_only
            n_dec = max(1, int(args.n_decoys))
            print(f"[dock] Direct FlexPepDock refinement ({n_dec} replicates)...", flush=True)
            for k in range(1, n_dec + 1):
                p = complex_pose.clone()
                if k > 1:
                    j_tmp = vector1_int(); j_tmp.append(jump_id)
                    setup_foldtree(p, partners_str, j_tmp)
                    RigidBodyPerturbMover(j_tmp[1], 3.0, 1.0).apply(p)
                candidates.append(_refine_and_score(p, "flexpepdock_refine", k))

        # Rank all docked complexes: in-pocket first (site mode), in-contact first (dSASA >= 50 A^2),
        # then by InterfaceAnalyzer dG_separated and total_score.
        candidates.sort(
            key=lambda r: (
                0 if r.get("in_pocket", True) else 1,
                0 if float(r.get("dSASA_int", 0.0)) >= 50.0 else 1,
                r["dG_separated"],
                r["total_score"],
            )
        )

        best = candidates[0]
        best_pdb = out_dir / "best_complex.pdb"
        best["pose"].dump_pdb(str(best_pdb))
        if args.peptide_topology == "cyclic":
            inject_cyclic_conect(best_pdb, peptide_chain=pep_chain_id)

        model_rows = []
        for rank, rec in enumerate(candidates, start=1):
            mpdb = out_dir / f"dock_model_{rank}.pdb"
            rec["pose"].dump_pdb(str(mpdb))
            if args.peptide_topology == "cyclic":
                inject_cyclic_conect(mpdb, peptide_chain=pep_chain_id)
            row = {k: v for k, v in rec.items() if k != "pose"}
            row["rank"] = rank
            row["pdb"] = mpdb.name
            model_rows.append(row)

        # Write dock_scores.csv
        cols = ["rank", "model_id", "stage", "dG_separated", "dSASA_int", "dG_per_100_dSASA",
                "packstat", "interface_hbonds", "delta_unsat_hbonds", "n_interface_residues",
                "min_site_ca_dist_A", "site_dist_A", "min_site_res_dist_A", "in_pocket",
                "total_score", "cyclic_bond_C_N_A", "pdb"]
        csv_lines = [",".join(cols)]
        for r in model_rows:
            csv_lines.append(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols))
        (out_dir / "dock_scores.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

        # Inspect any ncAA residues inside the best docked complex
        ncaa_checks = []
        if args.tag:
            t_up = args.tag.strip().upper()
            for i in range(pep_start, pep_end + 1):
                if best["pose"].residue(i).name3().strip().upper() == t_up:
                    ncaa_checks.append(_inspect_ncaa_residue(best["pose"], i))

        pep_seq = "-".join(best["pose"].residue(i).name3().strip() for i in range(pep_start, pep_end + 1))
        summary = {
            "ok": True,
            "dock_mode": args.dock_mode,
            "flexpepdock_enabled": do_fpd,
            "peptide_topology": args.peptide_topology,
            "partners": partners_str,
            "receptor_chains": rec_chains_list,
            "peptide_chain": pep_chain_id,
            "receptor_n_res": rec_end,
            "peptide_n_res": pep_end - pep_start + 1,
            "peptide_sequence": f"cyclo({pep_seq})" if args.peptide_topology == "cyclic" else pep_seq,
            "tag": args.tag.strip().upper() if args.tag else None,
            "site_center": site_center_out,
            "site_radius_A": site_radius_out,
            "resolved_site_residues": resolved_site_records,
            "unmatched_site_tokens": unmatched_site_tokens,
            "site_constraints_cst": (out_dir / "site_constraints.cst").read_text(encoding="utf-8") if (out_dir / "site_constraints.cst").is_file() else None,
            "best_dG_separated": best["dG_separated"],
            "best_dSASA_int": best["dSASA_int"],
            "best_packstat": best["packstat"],
            "best_interface_hbonds": best["interface_hbonds"],
            "best_total_score": best["total_score"],
            "best_site_dist_A": best.get("site_dist_A"),
            "best_min_site_ca_dist_A": best.get("min_site_ca_dist_A"),
            "best_min_site_res_dist_A": best.get("min_site_res_dist_A"),
            "best_in_pocket": best.get("in_pocket"),
            "best_cyclic_bond_C_N_A": best["cyclic_bond_C_N_A"],
            "ncaa_checks": ncaa_checks,
            "models": model_rows,
            "global_screen": global_screen_rows,
            "best_pdb": str(best_pdb),
            "elapsed_s": round(time.time() - t_start, 2),
        }
        (out_dir / "dock_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"DONE: {summary['peptide_sequence']} -> {partners_str} "
            f"best dG={summary['best_dG_separated']:.2f} REU, dSASA={summary['best_dSASA_int']:.1f} A^2 "
            f"in {summary['elapsed_s']}s",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
