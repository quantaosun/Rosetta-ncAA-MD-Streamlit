#!/usr/bin/env python3
"""
Standalone Dedicated Rosetta FlexPepDock Refinement Runner (Step 4).

Exposes the official Rosetta `FlexPepDockingProtocol` / `FlexPepDockingFlags`
refinement knobs cleanly without mixing them with coarse rigid-body docking:
  - `-pep_refine`: full-atom Monte Carlo with Minimization (MCM) optimizing
    peptide backbone, sidechains, and rigid-body interface orientation
  - `-lowres_preoptimize`: centroid pre-optimization (canonical peptides only;
    explicitly guarded when custom full-atom-only ncAA `.params` are loaded)
  - `-min_receptor_bb`: allow receptor interface backbone flexibility
  - `-ex1` / `-ex2aro` / `-use_input_sc`: Dunbrack sidechain rotamer expansion
  - `rb_rot_size` / `rb_trans_size`: initial rigid-body perturbation per replicate
  - Cyclic Macrocycle Guard: preserves head-to-tail `C(last)-N(first)` amide bond
    via `DeclareBond` + `PeptideCyclizeMover` + interface-focused constrained
    `FastRelax`, verifying exact closure bond length, angles, and `omega`.

Computes before-vs-after `InterfaceAnalyzerMover` metrics (`dG_separated`,
`dSASA_int`, `dG/100 A^2`, `packstat`, `interface_hbonds`, `delta_unsat_hbonds`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_docking_flexpepdock import (  # noqa: E402
    _analyze_interface,
    validate_pdb_ncaa_tags,
)
from run_peptide_bench import (  # noqa: E402
    _angle_deg_np,
    _dihedral_deg_np,
    _inspect_ncaa_residue,
    _stage_params_and_sidecars,
    inject_cyclic_conect,
)


def _measure_complex_cyclic_closure(pose, pep_start: int, pep_end: int) -> dict:
    def _pt(r: int, a: str) -> np.ndarray:
        v = pose.residue(r).xyz(a)
        return np.array([float(v.x), float(v.y), float(v.z)], dtype=float)

    ca_n, c_n = _pt(pep_end, "CA"), _pt(pep_end, "C")
    n_1, ca_1 = _pt(pep_start, "N"), _pt(pep_start, "CA")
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


def _reclose_cyclic_interface(
    pose,
    pep_start: int,
    pep_end: int,
    sf_cyc,
    jump_id: int,
    min_rec_bb: bool = False,
    iface_radius: float = 8.0,
) -> None:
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

    mm = MoveMap()
    mm.set_bb(False)
    mm.set_chi(False)
    mm.set_jump(jump_id, True)
    for i in range(pep_start, pep_end + 1):
        mm.set_bb(i, True)
        mm.set_chi(i, True)
    nbr_vec = NeighborhoodResidueSelector(ChainSelector(pep_chain), float(iface_radius), False).apply(pose)
    for i in range(1, pose.total_residue() + 1):
        if nbr_vec[i]:
            mm.set_chi(i, True)
            if min_rec_bb:
                mm.set_bb(i, True)

    fr = FastRelax(sf_cyc, 1)
    fr.set_movemap(mm)
    fr.apply(pose)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run dedicated Rosetta FlexPepDock refinement on a docked complex.")
    ap.add_argument("--complex-pdb", required=True, help="Docked receptor+peptide complex PDB (from Step 3 or upload)")
    ap.add_argument("--peptide-chain", default="P", help="Peptide chain ID in complex PDB")
    ap.add_argument("--peptide-topology", choices=["linear", "cyclic"], default="linear")
    ap.add_argument("--params", default=None, help="Optional primary ncAA .params file")
    ap.add_argument("--rotamers", default=None, help="Optional primary PDB_ROTAMERS file")
    ap.add_argument("--tag", default=None, help="Primary 3-char ncAA residue code (IO_STRING)")
    ap.add_argument("--extra-params", action="append", default=[], help="Additional ncAA .params path(s) for multi-ncAA peptides")
    ap.add_argument("--extra-rotamers", action="append", default=[], help="Additional PDB_ROTAMERS path(s)")
    ap.add_argument("--extra-tag", action="append", default=[], help="Additional 3-char ncAA tag(s)")
    ap.add_argument("--n-struct", type=int, default=4, help="Number of FlexPepDock refinement decoys")
    ap.add_argument("--lowres-preoptimize", action="store_true", help="Enable -lowres_preoptimize (canonical peptides only)")
    ap.add_argument("--min-receptor-bb", action="store_true", help="Enable -min_receptor_bb (flexible receptor interface backbone)")
    ap.add_argument("--ex1", action="store_true", default=True)
    ap.add_argument("--no-ex1", action="store_true")
    ap.add_argument("--ex2aro", action="store_true", default=True)
    ap.add_argument("--no-ex2aro", action="store_true")
    ap.add_argument("--use-input-sc", action="store_true", default=True)
    ap.add_argument("--no-use-input-sc", action="store_true")
    ap.add_argument("--rb-rot-size", type=float, default=5.0, help="Initial rigid-body rotation jitter per decoy (deg)")
    ap.add_argument("--rb-trans-size", type=float, default=1.0, help="Initial rigid-body translation jitter per decoy (A)")
    ap.add_argument("--cyclic-closure-weight", type=float, default=5.0, help="Cyclic closure constraint weight")
    ap.add_argument("--interface-relax-radius", type=float, default=8.0, help="Interface sidechain relax radius (A) for cyclic guard")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True, help="Output directory")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cpath = Path(args.complex_pdb).resolve()

    loaded_tags_set: set[str] = set()
    if args.tag:
        loaded_tags_set.add(args.tag.strip().upper())
    for et in args.extra_tag or []:
        if et.strip():
            loaded_tags_set.add(et.strip().upper())
    for ep in args.extra_params or []:
        loaded_tags_set.add(Path(ep.split("=", 1)[-1]).stem.strip().upper()[:3])

    # Fail-fast check: verify all ncAAs in complex PDB match loaded --tag / --params
    validate_pdb_ncaa_tags(cpath, loaded_tags_set)

    use_lowres = bool(args.lowres_preoptimize)
    if use_lowres and (args.params or args.extra_params):
        print(
            "[flexpepdock] WARNING: -lowres_preoptimize switches to centroid mode, which lacks custom full-atom ncAA "
            ".params; disabling -lowres_preoptimize automatically to keep full-atom ncAA intact.",
            flush=True,
        )
        use_lowres = False

    stage_dir = Path(tempfile.mkdtemp(prefix="ncaa_fpd_"))
    try:
        extra_opts = [
            "-mute all",
            "-ignore_unrecognized_res",
            "-ignore_zero_occupancy false",
            "-pep_refine",
            f"-constant_seed -jran {int(args.seed)}",
        ]
        if args.ex1 and not args.no_ex1:
            extra_opts.append("-ex1")
        if args.ex2aro and not args.no_ex2aro:
            extra_opts.append("-ex2aro")
        if args.use_input_sc and not args.no_use_input_sc:
            extra_opts.append("-use_input_sc")
        if use_lowres:
            extra_opts.append("-lowres_preoptimize")
        if args.min_receptor_bb:
            extra_opts.append("-min_receptor_bb")

        extra_res_fa_paths: list[str] = []
        if args.params:
            st = _stage_params_and_sidecars(
                Path(args.params).resolve(),
                stage_dir,
                Path(args.rotamers).resolve() if args.rotamers else None,
            )
            extra_res_fa_paths.append(str(st["params"]))

        extra_rot_map: dict[str, Path] = {}
        for er in args.extra_rotamers or []:
            if "=" in er:
                k, v = er.split("=", 1)
                extra_rot_map[k.strip().upper()[:3]] = Path(v).resolve()
            else:
                p = Path(er).resolve()
                extra_rot_map[p.stem.split("_")[0].upper()[:3]] = p
        for idx, ep in enumerate(args.extra_params or []):
            if "=" in ep:
                k, v = ep.split("=", 1)
                etag = k.strip().upper()[:3]
                ppath = Path(v).resolve()
            else:
                ppath = Path(ep).resolve()
                etag = ppath.stem.strip().upper()[:3]
            sub_stage = stage_dir / f"extra_{idx}_{etag}"
            sub_stage.mkdir(parents=True, exist_ok=True)
            st = _stage_params_and_sidecars(ppath, sub_stage, extra_rot_map.get(etag))
            extra_res_fa_paths.append(str(st["params"]))
        if extra_res_fa_paths:
            extra_opts.append("-extra_res_fa " + " ".join(extra_res_fa_paths))

        import pyrosetta
        from pyrosetta.rosetta.core.pose import (
            remove_lower_terminus_type_from_pose_residue,
            remove_upper_terminus_type_from_pose_residue,
        )
        from pyrosetta.rosetta.core.scoring import ScoreType
        from pyrosetta.rosetta.protocols.docking import FaDockingSlideIntoContact, setup_foldtree
        from pyrosetta.rosetta.protocols.flexpep_docking import FlexPepDockingProtocol
        from pyrosetta.rosetta.protocols.rigid import RigidBodyPerturbMover
        from pyrosetta.rosetta.protocols.simple_moves import DeclareBond
        from pyrosetta.rosetta.utility import vector1_int

        pyrosetta.init(extra_options=" ".join(extra_opts))
        sf = pyrosetta.get_fa_scorefxn()
        sf_cyc = sf.clone()
        w_cyc = max(1.0, float(args.cyclic_closure_weight))
        sf_cyc.set_weight(ScoreType.atom_pair_constraint, w_cyc)
        sf_cyc.set_weight(ScoreType.angle_constraint, w_cyc)
        sf_cyc.set_weight(ScoreType.dihedral_constraint, w_cyc)

        base_pose = pyrosetta.pose_from_pdb(str(cpath))
        pdb_info = base_pose.pdb_info()
        # Ensure Rosetta Conformation chain endings match PDB chain boundaries
        # (Rosetta's PDB reader can merge chain IDs when cyclic LINK records are present).
        for i in range(1, base_pose.total_residue()):
            if pdb_info.chain(i) != pdb_info.chain(i + 1):
                base_pose.conformation().insert_chain_ending(i)
        chain_order: list[str] = []
        for i in range(1, base_pose.total_residue() + 1):
            ch = pdb_info.chain(i).upper()
            if ch not in chain_order:
                chain_order.append(ch)
        if len(chain_order) < 2:
            raise ValueError("Input complex PDB must have at least 2 chains (receptor + peptide).")

        pep_ch = args.peptide_chain.strip().upper()[:1]
        if pep_ch not in chain_order:
            pep_ch = chain_order[-1]
        rec_chains = [c for c in chain_order if c != pep_ch]
        pep_indices = [i for i in range(1, base_pose.total_residue() + 1) if pdb_info.chain(i).upper() == pep_ch]
        pep_start, pep_end = min(pep_indices), max(pep_indices)
        rec_end = pep_start - 1
        if rec_end < 1:
            raise ValueError("Receptor chain(s) must appear before the peptide chain in the complex PDB.")

        if args.peptide_topology == "cyclic":
            if base_pose.residue(pep_start).is_lower_terminus():
                remove_lower_terminus_type_from_pose_residue(base_pose, pep_start)
            if base_pose.residue(pep_end).is_upper_terminus():
                remove_upper_terminus_type_from_pose_residue(base_pose, pep_end)
            db = DeclareBond()
            db.set(pep_end, "C", pep_start, "N", False)
            db.apply(base_pose)

        partners_str = f"{''.join(rec_chains)}_{pep_ch}"
        jumps = vector1_int()
        jumps.append(base_pose.num_jump())
        setup_foldtree(base_pose, partners_str, jumps)
        jump_id = jumps[1]

        # Measure baseline (pre-FlexPepDock) interface score
        init_total = float(sf(base_pose))
        init_iface = _analyze_interface(base_pose, sf, jump_id)
        print(
            f"[flexpepdock] Input complex {partners_str}: init dG={init_iface['dG_separated']:.2f} REU, "
            f"dSASA={init_iface['dSASA_int']:.1f} A^2, total={init_total:.2f} REU",
            flush=True,
        )

        fpd = FlexPepDockingProtocol()
        n_struct = max(1, int(args.n_struct))
        results: list[dict] = []

        for k in range(1, n_struct + 1):
            p = base_pose.clone()
            j_tmp = vector1_int(); j_tmp.append(jump_id)
            setup_foldtree(p, partners_str, j_tmp)
            if k > 1 and (args.rb_rot_size > 0.0 or args.rb_trans_size > 0.0):
                RigidBodyPerturbMover(j_tmp[1], float(args.rb_rot_size), float(args.rb_trans_size)).apply(p)
                FaDockingSlideIntoContact(j_tmp[1]).apply(p)
            fpd.apply(p)
            if args.peptide_topology == "cyclic":
                _reclose_cyclic_interface(
                    p, pep_start, pep_end, sf_cyc, j_tmp[1],
                    min_rec_bb=bool(args.min_receptor_bb),
                    iface_radius=float(args.interface_relax_radius),
                )
            j_tmp2 = vector1_int(); j_tmp2.append(jump_id)
            setup_foldtree(p, partners_str, j_tmp2)
            tot = float(sf(p))
            iface = _analyze_interface(p, sf, j_tmp2[1])
            cyc_info = _measure_complex_cyclic_closure(p, pep_start, pep_end) if args.peptide_topology == "cyclic" else None
            cyc_d = cyc_info["c_n_dist_A"] if cyc_info else None
            rank_penalty = 5000.0 if (cyc_info is not None and not cyc_info["ring_closed_ok"]) else 0.0
            print(
                f"  [FlexPepDock {k:2d}/{n_struct}] dG={iface['dG_separated']:7.2f} REU "
                f"(Δ={iface['dG_separated'] - init_iface['dG_separated']:+6.2f})  "
                f"dSASA={iface['dSASA_int']:6.1f} A^2  hb={iface['interface_hbonds']}  "
                f"total={tot:7.2f}"
                + (f"  cyc_CN={cyc_d:.3f}A ({cyc_info['closure_isomer']})" if cyc_info else "")
                + f"  ({time.time() - t_start:.1f}s)",
                flush=True,
            )
            results.append({
                "model_id": k,
                "stage": "flexpepdock",
                "total_score": round(tot, 3),
                **iface,
                "delta_dG_vs_input": round(iface["dG_separated"] - init_iface["dG_separated"], 3),
                "cyclic_bond_C_N_A": cyc_d,
                "cyclic_closure": cyc_info,
                "rank_key": (iface["dG_separated"] + rank_penalty, tot),
                "pose": p,
            })

        results.sort(key=lambda r: r["rank_key"])
        best = results[0]
        best_pdb = out_dir / "best_refined_complex.pdb"
        best["pose"].dump_pdb(str(best_pdb))
        if args.peptide_topology == "cyclic":
            inject_cyclic_conect(best_pdb, peptide_chain=pep_ch)

        model_rows = []
        for rank, rec in enumerate(results, start=1):
            mpdb = out_dir / f"fpd_model_{rank}.pdb"
            rec["pose"].dump_pdb(str(mpdb))
            if args.peptide_topology == "cyclic":
                inject_cyclic_conect(mpdb, peptide_chain=pep_ch)
            row = {k: v for k, v in rec.items() if k not in ("pose", "rank_key", "cyclic_closure")}
            row["rank"] = rank
            row["pdb"] = mpdb.name
            model_rows.append(row)

        ncaa_checks = []
        if args.tag:
            t_up = args.tag.strip().upper()
            for i in range(pep_start, pep_end + 1):
                if best["pose"].residue(i).name3().strip().upper() == t_up:
                    ncaa_checks.append(_inspect_ncaa_residue(best["pose"], i))

        pep_seq = "-".join(best["pose"].residue(i).name3().strip() for i in range(pep_start, pep_end + 1))
        summary = {
            "ok": True,
            "protocol": "FlexPepDockingProtocol",
            "flags": {
                "pep_refine": True,
                "lowres_preoptimize": use_lowres,
                "min_receptor_bb": bool(args.min_receptor_bb),
                "ex1": bool(args.ex1 and not args.no_ex1),
                "ex2aro": bool(args.ex2aro and not args.no_ex2aro),
                "use_input_sc": bool(args.use_input_sc and not args.no_use_input_sc),
                "rb_rot_size": float(args.rb_rot_size),
                "rb_trans_size": float(args.rb_trans_size),
                "n_struct": n_struct,
            },
            "peptide_topology": args.peptide_topology,
            "partners": partners_str,
            "receptor_chains": rec_chains,
            "peptide_chain": pep_ch,
            "receptor_n_res": rec_end,
            "peptide_n_res": pep_end - pep_start + 1,
            "peptide_sequence": f"cyclo({pep_seq})" if args.peptide_topology == "cyclic" else pep_seq,
            "tag": args.tag.strip().upper() if args.tag else None,
            "initial_dG_separated": init_iface["dG_separated"],
            "initial_dSASA_int": init_iface["dSASA_int"],
            "initial_total_score": round(init_total, 3),
            "best_dG_separated": best["dG_separated"],
            "delta_dG_improvement": round(best["dG_separated"] - init_iface["dG_separated"], 3),
            "best_dSASA_int": best["dSASA_int"],
            "best_packstat": best["packstat"],
            "best_interface_hbonds": best["interface_hbonds"],
            "best_total_score": best["total_score"],
            "best_cyclic_bond_C_N_A": best["cyclic_bond_C_N_A"],
            "best_cyclic_closure": best["cyclic_closure"],
            "ncaa_checks": ncaa_checks,
            "models": model_rows,
            "best_pdb": str(best_pdb),
            "elapsed_s": round(time.time() - t_start, 2),
        }
        (out_dir / "fpd_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"DONE: FlexPepDock {summary['peptide_sequence']} -> {partners_str} "
            f"dG: {summary['initial_dG_separated']:.2f} -> {summary['best_dG_separated']:.2f} REU "
            f"in {summary['elapsed_s']}s",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
