#!/usr/bin/env python3
"""
Canonical AmberTools (tleap) + OpenMM Explicit-Solvent TIP3P MD Runner
for Protein–Peptide Complexes (with arbitrary ncAA residues, linear or cyclic).

Follows the standard Ambertools-OpenMM-MD workflow (ff14SB + GAFF2 + TIP3PBOX +
Na+/Cl- neutralization / physiological salt + PME + MonteCarloBarostat NPT +
LangevinMiddleIntegrator) with zero Rosetta dependency after Step 4:

  1. Rosetta -> AMBER PDB sanitization:
       - Strips ALL hydrogens (receptor, canonical peptide, AND ncAA) so `tleap`
         places exact ff14SB and `.prepin` hydrogens with zero atom-name conflicts.
       - Maps HIS -> HIE, strips OXT on cyclic peptides, adds TER between receptor chains.
  2. ncAA AMBER parameter resolution (strict one-time Step 1 QM/RESP):
       - Requires the validated QM/RESP `<TAG>_amber.prepin` + `<TAG>_amber.frcmod`
         (+ `<TAG>_gaff2.frcmod`) produced once in Step 1 (or Published ncAA Library).
       - Never silently swaps to a different charge model (e.g. AM1-BCC) so
         electrostatics stay 100% consistent with ff14SB + TIP3P.
  3. Canonical `tleap` topology build:
       - Receptor loaded first (standard ff14SB termini), then cyclic/linear peptide
         (`clearPdbResMap` + `bond pep.<N>.C pep.1.N` for cyclic), combined into `cplx`.
       - Explicit TIP3P (default): `solvateBox cplx TIP3PBOX <pad>` + `addIonsRand`
         neutralization (and optional 0.15 M NaCl physiological salt).
       - Implicit GBn2 (optional fast preview): `set default PBRadii mbondi3`.
  4. Canonical OpenMM MD:
       - Auto-selects fastest platform (`CUDA` -> `OpenCL` -> `CPU`).
       - Explicit TIP3P: PME (1.0 nm cutoff, ewaldErrorTolerance=5e-4), HBonds,
         rigidWater=True, MonteCarloBarostat(1 atm, T, 25), LangevinMiddleIntegrator.
       - Saves `complex.prmtop`, `complex.inpcrd`, `complex_box.pdb`, `trajectory.dcd`,
         `md_log.csv`, standalone `run_openmm_explicit.py` production script, full
         solvated final PDB, and water/ion-stripped `complex_md_final.pdb` for clean 3D viewing.
"""

from __future__ import annotations

import argparse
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

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_peptide_bench import (  # noqa: E402
    AA3_TO_1,
    ROSETTA_D_PDB3_TO_AMBER,
    _amber_atom_name,
    _is_pdb_hydrogen,
    _kabsch_rmsd,
    _parse_prepin_atom_names,
    inject_cyclic_conect,
)

SOLVENT_RESNAMES = {"WAT", "HOH", "TIP3", "NA", "NA+", "CL", "CL-", "K", "K+", "MG", "MG2"}


def _ensure_conda_bin_on_path() -> dict[str, str]:
    """Ensure AmberTools binaries beside sys.executable are on PATH."""
    env = os.environ.copy()
    bin_dir = str(Path(sys.executable).parent)
    cur_path = env.get("PATH", "")
    if bin_dir not in cur_path.split(os.pathsep):
        env["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir
    return env


def _superpose_and_rmsd(
    mobile_ref_pts: np.ndarray,
    target_ref_pts: np.ndarray,
    mobile_eval_pts: np.ndarray,
    target_eval_pts: np.ndarray,
) -> float:
    """Align mobile_ref_pts onto target_ref_pts via Kabsch, then compute RMSD on eval points."""
    c_mob = mobile_ref_pts.mean(axis=0)
    c_tgt = target_ref_pts.mean(axis=0)
    a = mobile_ref_pts - c_mob
    b = target_ref_pts - c_tgt
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    eval_aligned = (mobile_eval_pts - c_mob) @ rot + c_tgt
    return float(np.sqrt(((eval_aligned - target_eval_pts) ** 2).sum(axis=1).mean()))


def _split_complex_for_tleap(
    complex_pdb: Path,
    peptide_chain: str,
    peptide_topology: str,
    prepin_atoms: set[str],
    rec_out: Path,
    pep_out: Path,
) -> dict:
    """Convert Rosetta-output complex PDB into clean AMBER heavy-atom receptor & peptide PDBs.

    Strips ALL hydrogens (canonical AND ncAA) so `tleap` builds 100% consistent ff14SB + prepin
    hydrogens with zero Rosetta-vs-AMBER hydrogen atom-name conflicts.
    """
    pep_ch = peptide_chain.strip().upper()[:1]
    rec_lines: list[str] = []
    pep_lines: list[str] = []
    prev_rec_chain = None
    rec_res_keys: set[tuple[str, str]] = set()
    pep_res_keys: set[tuple[str, str]] = set()
    non_std_in_pep: set[str] = set()

    for line in complex_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        raw_aname = line[12:16].strip()
        resname = line[17:20].strip().upper()
        ch = (line[21:22].strip() or "A").upper()
        resseq = line[22:27]
        elem = line[76:78] if len(line) >= 78 else ""

        # Strip ALL hydrogens (canonical and ncAA) so tleap places exact AMBER template hydrogens
        if _is_pdb_hydrogen(raw_aname, elem):
            continue

        if ch == pep_ch:
            pep_res_keys.add((ch, resseq))
            if resname in AA3_TO_1 or resname in ROSETTA_D_PDB3_TO_AMBER:
                if peptide_topology == "cyclic" and raw_aname == "OXT":
                    continue
                if resname in ROSETTA_D_PDB3_TO_AMBER:
                    line = line[:17] + f"{ROSETTA_D_PDB3_TO_AMBER[resname]:<3s}" + line[20:]
                elif resname == "HIS":
                    line = line[:17] + "HIE" + line[20:]
                pep_lines.append("ATOM  " + line[6:])
            else:
                non_std_in_pep.add(resname)
                if raw_aname in prepin_atoms:
                    new_nm = raw_aname
                else:
                    new_nm = _amber_atom_name(raw_aname)
                an_field = new_nm if len(new_nm) == 4 else f" {new_nm:<3s}"
                pep_lines.append("ATOM  " + line[6:12] + an_field[:4] + line[16:])
        else:
            if resname not in AA3_TO_1:
                continue
            if prev_rec_chain is not None and ch != prev_rec_chain:
                rec_lines.append("TER")
            prev_rec_chain = ch
            rec_res_keys.add((ch, resseq))
            if resname == "HIS":
                line = line[:17] + "HIE" + line[20:]
            rec_lines.append("ATOM  " + line[6:])

    if not rec_lines:
        raise ValueError(f"No receptor protein atoms found (excluding peptide chain '{pep_ch}').")
    if not pep_lines:
        raise ValueError(f"No peptide atoms found for peptide chain '{pep_ch}'.")

    rec_lines.append("TER")
    rec_lines.append("END")
    pep_lines.append("TER")
    pep_lines.append("END")
    rec_out.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
    pep_out.write_text("\n".join(pep_lines) + "\n", encoding="utf-8")
    return {
        "n_receptor_res": len(rec_res_keys),
        "n_peptide_res": len(pep_res_keys),
        "non_std_peptide_residues": sorted(non_std_in_pep),
    }


def _select_openmm_platform(requested: str = "auto"):
    """Select the fastest working OpenMM platform (CUDA -> OpenCL -> CPU).

    Note: Apple Silicon OpenCL supports single precision (not double/mixed), whereas CUDA
    supports mixed precision cleanly.
    """
    from openmm import Platform

    avail = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    req = (requested or "auto").strip()

    def _props_for(name: str) -> dict[str, str]:
        if name == "CUDA":
            return {"Precision": "mixed"}
        if name == "OpenCL":
            return {"Precision": "single"}
        return {}

    if req.lower() != "auto":
        if req not in avail:
            raise ValueError(f"Requested OpenMM platform '{req}' not available (installed: {avail}).")
        return Platform.getPlatformByName(req), _props_for(req), req

    for cand in ("CUDA", "OpenCL", "CPU"):
        if cand in avail:
            return Platform.getPlatformByName(cand), _props_for(cand), cand
    return Platform.getPlatformByName(avail[0]), {}, avail[0]


def _write_solute_only_pdb(topology, positions, out_path: Path, is_cyclic: bool = False) -> str:
    """Write a clean water/ion-stripped solute PDB for interactive 3D visualization."""
    from openmm.app import Modeller, PDBFile

    mod = Modeller(topology, positions)
    to_delete = [res for res in mod.topology.residues() if res.name.strip().upper() in SOLVENT_RESNAMES]
    if to_delete:
        mod.delete(to_delete)
    solute_chains = list(mod.topology.chains())
    pep_chain = solute_chains[-1].id if solute_chains else "B"
    with open(out_path, "w", encoding="utf-8") as fh:
        PDBFile.writeFile(mod.topology, mod.positions, fh)
    if is_cyclic:
        inject_cyclic_conect(out_path, peptide_chain=pep_chain)
    return pep_chain


def _generate_standalone_openmm_script(
    temperature_k: float = 300.0,
    pressure_atm: float = 1.0,
    cutoff_nm: float = 1.0,
    eq_ns: float = 2.0,
    prod_ns: float = 10.0,
) -> str:
    """Generate a standalone Ambertools-OpenMM-MD production script for cluster / GPU handoff."""
    eq_steps = int(round(eq_ns * 500_000))
    prod_steps = int(round(prod_ns * 500_000))
    return f'''#!/usr/bin/env python3
"""
Standalone OpenMM Explicit-Solvent TIP3P Production MD Script
(Canonical Ambertools-OpenMM-MD workflow: PME + MonteCarloBarostat NPT + LangevinMiddleIntegrator).

Run in the folder containing `complex.prmtop` and `complex.inpcrd`:
    python run_openmm_explicit.py
"""
from sys import stdout
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, Platform, unit
from openmm.app import AmberInpcrdFile, AmberPrmtopFile, DCDReporter, HBonds, PDBFile, PME, Simulation, StateDataReporter

prmtop = AmberPrmtopFile("complex.prmtop")
inpcrd = AmberInpcrdFile("complex.inpcrd")

nonbondedMethod = PME
nonbondedCutoff = {cutoff_nm:.2f} * unit.nanometers
ewaldErrorTolerance = 0.0005
constraints = HBonds
rigidWater = True
constraintTolerance = 1e-6

dt = 0.002 * unit.picoseconds
temperature = {temperature_k:.1f} * unit.kelvin
friction = 1.0 / unit.picosecond
pressure = {pressure_atm:.2f} * unit.atmospheres
barostatInterval = 25

minimizationSteps = 5000
equilibrationSteps = {eq_steps}   # {eq_ns:.1f} ns
productionSteps = {prod_steps}    # {prod_ns:.1f} ns

avail = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
plat_name = next((p for p in ("CUDA", "OpenCL", "CPU") if p in avail), avail[0])
platform = Platform.getPlatformByName(plat_name)
props = {{"Precision": "mixed"}} if plat_name == "CUDA" else ({{"Precision": "single"}} if plat_name == "OpenCL" else {{}})
print(f"Using OpenMM platform: {{plat_name}}")

system = prmtop.createSystem(
    nonbondedMethod=nonbondedMethod,
    nonbondedCutoff=nonbondedCutoff,
    constraints=constraints,
    rigidWater=rigidWater,
    ewaldErrorTolerance=ewaldErrorTolerance,
)
system.addForce(MonteCarloBarostat(pressure, temperature, barostatInterval))
integrator = LangevinMiddleIntegrator(temperature, friction, dt)
integrator.setConstraintTolerance(constraintTolerance)
simulation = Simulation(prmtop.topology, system, integrator, platform, props)
simulation.context.setPositions(inpcrd.positions)
if inpcrd.boxVectors is not None:
    simulation.context.setPeriodicBoxVectors(*inpcrd.boxVectors)

print("1. Energy minimization...")
simulation.minimizeEnergy(maxIterations=minimizationSteps)

print(f"2. NPT Equilibration ({{equilibrationSteps * 2e-6:.2f}} ns)...")
simulation.context.setVelocitiesToTemperature(temperature)
simulation.reporters.append(
    StateDataReporter(stdout, 5000, totalSteps=equilibrationSteps,
                      step=True, time=True, speed=True, progress=True,
                      remainingTime=True, potentialEnergy=True, temperature=True, separator="\\t")
)
simulation.step(equilibrationSteps)
simulation.reporters.clear()

print(f"3. NPT Production ({{productionSteps * 2e-6:.2f}} ns)...")
simulation.reporters.append(DCDReporter("prot_pep_prod.dcd", 5000))
simulation.reporters.append(
    StateDataReporter("prot_pep_prod.log", 1000, totalSteps=productionSteps,
                      step=True, time=True, speed=True, progress=True,
                      remainingTime=True, potentialEnergy=True, temperature=True, separator="\\t")
)
simulation.reporters.append(
    StateDataReporter(stdout, 5000, totalSteps=productionSteps,
                      step=True, time=True, speed=True, progress=True,
                      remainingTime=True, potentialEnergy=True, temperature=True, separator="\\t")
)
simulation.currentStep = 0
simulation.step(productionSteps)

positions = simulation.context.getState(getPositions=True).getPositions()
with open("prot_pep_final.pdb", "w") as fh:
    PDBFile.writeFile(prmtop.topology, positions, fh)
print("Done! Saved prot_pep_prod.dcd and prot_pep_final.pdb")
'''


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run canonical AmberTools (tleap TIP3P/GBn2) + OpenMM MD on a docked protein–peptide complex."
    )
    ap.add_argument("--complex-pdb", required=True, help="Docked/refined complex PDB (receptor + peptide)")
    ap.add_argument("--peptide-chain", default="P", help="Chain ID of the docked peptide")
    ap.add_argument("--peptide-topology", choices=["linear", "cyclic"], default="linear")
    ap.add_argument("--tag", default=None, help="3-char ncAA residue code (if present in peptide)")
    ap.add_argument("--prepin", default=None, help="ncAA _amber.prepin (from Step 1 QM/RESP)")
    ap.add_argument("--frcmod", default=None, help="ncAA _amber.frcmod (ff14SB-filtered from Step 1 QM/RESP)")
    ap.add_argument("--gaff2-frcmod", default=None, help="ncAA _gaff2.frcmod (from Step 1 QM/RESP)")
    ap.add_argument("--extra-prepin", action="append", default=[], help="Additional ncAA _amber.prepin for multi-ncAA peptides (repeatable)")
    ap.add_argument("--extra-frcmod", action="append", default=[], help="Additional ncAA _amber.frcmod (repeatable)")
    ap.add_argument("--extra-gaff2-frcmod", action="append", default=[], help="Additional ncAA _gaff2.frcmod (repeatable)")
    ap.add_argument(
        "--solvent-model",
        choices=["explicit_tip3p", "implicit_gbn2"],
        default="explicit_tip3p",
        help="Solvent model: canonical explicit TIP3P water box (PME + NPT) or fast implicit GBn2",
    )
    ap.add_argument("--box-pad-a", type=float, default=10.0, help="TIP3PBOX solvent padding around complex (A)")
    ap.add_argument("--ionic-strength-m", type=float, default=0.15, help="Additional NaCl ionic strength in M (0.0 = neutralize only)")
    ap.add_argument("--platform", default="auto", help="OpenMM platform: auto (CUDA->OpenCL->CPU), CUDA, OpenCL, or CPU")
    ap.add_argument("--md-ps", type=float, default=10.0, help="MD duration in ps (0 = energy minimization only)")
    ap.add_argument("--temperature-k", type=float, default=300.0)
    ap.add_argument("--pressure-atm", type=float, default=1.0)
    ap.add_argument("--receptor-restraint-k", type=float, default=1.0, help="Harmonic restraint on receptor backbone N/CA/C (kcal/mol/A^2; 0 = free)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix="ncaa_cplx_md_"))
    env = _ensure_conda_bin_on_path()

    try:
        tleap = shutil.which("tleap", path=env["PATH"])
        if not tleap or not Path(tleap).is_file():
            raise RuntimeError("tleap executable not found in PATH")

        prepin_atoms: set[str] = set()
        prepin_list: list[Path] = []
        frcmod_list: list[Path] = []
        gaff2_list: list[Path] = []
        amber_param_source = "canonical_only"

        def _stage_one(p_str: str | None, dest_list: list[Path], is_prepin: bool = False) -> Path | None:
            if not p_str:
                return None
            src = Path(p_str)
            if not src.is_file():
                return None
            dst = stage_dir / src.name
            shutil.copy2(src, dst)
            if dst not in dest_list:
                dest_list.append(dst)
            if is_prepin:
                prepin_atoms.update(_parse_prepin_atom_names(dst))
            return dst

        if _stage_one(args.prepin, prepin_list, is_prepin=True):
            amber_param_source = "resp"
        for ep in args.extra_prepin or []:
            if _stage_one(ep, prepin_list, is_prepin=True):
                amber_param_source = "resp"

        for f_str in ([args.frcmod] if args.frcmod else []) + list(args.extra_frcmod or []):
            dst_f = _stage_one(f_str, frcmod_list)
            if dst_f is not None and f_str:
                f_src = Path(f_str)
                if f_src.name.endswith("_amber.frcmod"):
                    sib = f_src.with_name(f_src.name.replace("_amber.frcmod", "_gaff2.frcmod"))
                    if sib.is_file():
                        _stage_one(str(sib), gaff2_list)

        for g_str in ([args.gaff2_frcmod] if args.gaff2_frcmod else []) + list(args.extra_gaff2_frcmod or []):
            _stage_one(g_str, gaff2_list)

        prepin_st = prepin_list[0] if prepin_list else None

        # First split complex to see if any non-canonical residue is present
        rec_pdb = stage_dir / "receptor_amber.pdb"
        pep_pdb = stage_dir / "peptide_amber.pdb"
        counts = _split_complex_for_tleap(
            Path(args.complex_pdb).resolve(),
            args.peptide_chain,
            args.peptide_topology,
            prepin_atoms,
            rec_pdb,
            pep_pdb,
        )
        n_rec_res = counts["n_receptor_res"]
        n_pep_res = counts["n_peptide_res"]
        non_std_pep = counts["non_std_peptide_residues"]

        # Fail fast if complex contains an ncAA without Step 1 QM/RESP .prepin
        if non_std_pep and prepin_st is None:
            err_msg = (
                f"Complex peptide contains non-canonical residue(s) {non_std_pep}, but no QM/RESP "
                f"`_amber.prepin` file was provided. Complete Step 1 (Psi4 QM + RESP, Stages 0–6) first "
                f"so the single validated RESP `.prepin`/`.frcmod` parameter set is used consistently."
            )
            summary = {
                "ok": False,
                "tleap_ok": False,
                "openmm_ok": False,
                "error": err_msg,
                "elapsed_s": round(time.time() - t_start, 2),
            }
            (out_dir / "complex_md_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(err_msg, flush=True)
            return 1

        # Also copy receptor/peptide AMBER PDBs & params to out_dir for full reproducibility
        shutil.copy2(rec_pdb, out_dir / "receptor_amber.pdb")
        shutil.copy2(pep_pdb, out_dir / "peptide_amber.pdb")

        # --- Build canonical AmberTools tleap script ---
        solvent_model = args.solvent_model
        box_pad = max(6.0, float(args.box_pad_a))
        ionic_m = max(0.0, float(args.ionic_strength_m))

        dry_prmtop = out_dir / "complex_dry.prmtop"
        dry_inpcrd = out_dir / "complex_dry.inpcrd"
        prmtop_path = out_dir / "complex.prmtop"
        inpcrd_path = out_dir / "complex.inpcrd"
        box_pdb_path = out_dir / "complex_box.pdb"

        lines = [
            "source leaprc.protein.ff14SB",
            "source leaprc.gaff2",
        ]
        if solvent_model == "explicit_tip3p":
            lines.append("source leaprc.water.tip3p")
        else:
            lines.append("set default PBRadii mbondi3")

        for p_st in prepin_list:
            lines.append(f"loadAmberPrep {p_st}")
        for g_st in gaff2_list:
            lines.append(f"loadAmberParams {g_st}")
        for f_st in frcmod_list:
            lines.append(f"loadAmberParams {f_st}")

        lines.append(f"rec = loadPdb {rec_pdb}")
        if args.peptide_topology == "cyclic":
            lines.append("clearPdbResMap")
        lines.append(f"pep = loadPdb {pep_pdb}")
        if args.peptide_topology == "cyclic":
            lines.append(f"bond pep.{n_pep_res}.C pep.1.N")
        lines.append("cplx = combine { rec pep }")

        if solvent_model == "explicit_tip3p":
            lines.append(f"saveAmberParm cplx {dry_prmtop} {dry_inpcrd}")
            lines.append(f"solvateBox cplx TIP3PBOX {box_pad:.1f}")
            lines.append("addIonsRand cplx Na+ 0")
            lines.append("addIonsRand cplx Cl- 0")
            if ionic_m > 0.0:
                # Estimate physiological salt pairs from solute bounding box + 2*pad
                # (1 M = 0.0006022 ions/A^3; exact neutralization already done above)
                coords = []
                for pth in (rec_pdb, pep_pdb):
                    for ln in pth.read_text(encoding="utf-8", errors="replace").splitlines():
                        if ln.startswith("ATOM  "):
                            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                arr = np.array(coords, dtype=float)
                spans = (arr.max(axis=0) - arr.min(axis=0)) + 2.0 * box_pad
                vol_a3 = float(spans[0] * spans[1] * spans[2])
                n_salt_pairs = max(1, int(round(vol_a3 * ionic_m * 0.0006022)))
                lines.append(f"addIonsRand cplx Na+ {n_salt_pairs} Cl- {n_salt_pairs}")
            lines.append("check cplx")
            lines.append(f"saveAmberParm cplx {prmtop_path} {inpcrd_path}")
            lines.append(f"savePdb cplx {box_pdb_path}")
        else:
            lines.append("check cplx")
            lines.append(f"saveAmberParm cplx {prmtop_path} {inpcrd_path}")
            lines.append(f"savePdb cplx {box_pdb_path}")
        lines.append("quit")

        leap_in = out_dir / "tleap_complex.in"
        leap_in.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print(
            f"[complex_md] tleap ({solvent_model}, params={amber_param_source}): "
            f"rec={n_rec_res} res + pep={n_pep_res} res ({args.peptide_topology})...",
            flush=True,
        )
        r = subprocess.run([tleap, "-f", str(leap_in)], cwd=stage_dir, env=env, capture_output=True, text=True)
        log_text = (r.stdout or "") + (r.stderr or "")
        (out_dir / "tleap_complex.log").write_text(log_text, encoding="utf-8")
        m_exit = re.search(r"Exiting LEaP:\s*Errors\s*=\s*(\d+);\s*Warnings\s*=\s*(\d+)", log_text)
        leap_errs = int(m_exit.group(1)) if m_exit else (0 if r.returncode == 0 else 1)

        if r.returncode != 0 or leap_errs > 0 or not prmtop_path.is_file() or prmtop_path.stat().st_size == 0:
            summary = {
                "ok": False,
                "tleap_ok": False,
                "openmm_ok": False,
                "solvent_model": solvent_model,
                "amber_param_source": amber_param_source,
                "error": f"tleap failed to build complex prmtop/inpcrd (errors={leap_errs})",
                "tleap_tail": "\n".join(log_text.splitlines()[-30:]),
                "elapsed_s": round(time.time() - t_start, 2),
            }
            (out_dir / "complex_md_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(summary["error"], flush=True)
            return 1

        # Save standalone Ambertools-OpenMM-MD handoff script
        standalone_script = out_dir / "run_openmm_explicit.py"
        standalone_script.write_text(
            _generate_standalone_openmm_script(
                temperature_k=float(args.temperature_k),
                pressure_atm=float(args.pressure_atm),
            ),
            encoding="utf-8",
        )

        # --- Canonical OpenMM Minimization + MD ---
        from openmm import (
            CustomExternalForce,
            LangevinMiddleIntegrator,
            MonteCarloBarostat,
            unit,
        )
        from openmm.app import (
            AmberInpcrdFile,
            AmberPrmtopFile,
            DCDReporter,
            GBn2,
            HBonds,
            NoCutoff,
            PDBFile,
            PME,
            Simulation,
            StateDataReporter,
        )

        prmtop = AmberPrmtopFile(str(prmtop_path))
        inpcrd = AmberInpcrdFile(str(inpcrd_path))

        all_res = list(prmtop.topology.residues())
        rec_res_list = all_res[:n_rec_res]
        pep_res_list = all_res[n_rec_res : n_rec_res + n_pep_res]
        n_total_atoms = prmtop.topology.getNumAtoms()
        n_waters = sum(1 for res in all_res if res.name.strip().upper() in ("WAT", "HOH", "TIP3"))
        n_ions = sum(1 for res in all_res if res.name.strip().upper() in ("NA", "NA+", "CL", "CL-", "K", "K+"))

        rec_ca_idx = [
            next(a.index for a in res.atoms() if a.name == "CA")
            for res in rec_res_list
            if any(a.name == "CA" for a in res.atoms())
        ]
        pep_ca_idx = [
            next(a.index for a in res.atoms() if a.name == "CA")
            for res in pep_res_list
            if any(a.name == "CA" for a in res.atoms())
        ]

        if solvent_model == "explicit_tip3p":
            system = prmtop.createSystem(
                nonbondedMethod=PME,
                nonbondedCutoff=1.0 * unit.nanometer,
                ewaldErrorTolerance=0.0005,
                constraints=HBonds,
                rigidWater=True,
            )
            system.addForce(
                MonteCarloBarostat(
                    float(args.pressure_atm) * unit.atmosphere,
                    float(args.temperature_k) * unit.kelvin,
                    25,
                )
            )
        else:
            system = prmtop.createSystem(
                nonbondedMethod=NoCutoff,
                constraints=HBonds,
                implicitSolvent=GBn2,
            )

        # Optional gentle positional restraints on receptor backbone N/CA/C
        k_restraint = max(0.0, float(args.receptor_restraint_k))
        if k_restraint > 0.0:
            k_kj_nm2 = k_restraint * 418.4  # 1 kcal/mol/A^2 = 418.4 kJ/mol/nm^2
            if solvent_model == "explicit_tip3p":
                restraint = CustomExternalForce("0.5 * k * periodicdistance(x, y, z, x0, y0, z0)^2")
            else:
                restraint = CustomExternalForce("0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
            restraint.addGlobalParameter("k", k_kj_nm2)
            restraint.addPerParticleParameter("x0")
            restraint.addPerParticleParameter("y0")
            restraint.addPerParticleParameter("z0")
            pos_nm = inpcrd.positions.value_in_unit(unit.nanometer)
            for res in rec_res_list:
                for atom in res.atoms():
                    if atom.name in ("N", "CA", "C"):
                        xyz = pos_nm[atom.index]
                        restraint.addParticle(atom.index, [float(xyz.x), float(xyz.y), float(xyz.z)])
            system.addForce(restraint)

        integrator = LangevinMiddleIntegrator(
            float(args.temperature_k) * unit.kelvin,
            1.0 / unit.picosecond,
            2.0 * unit.femtosecond,
        )
        integrator.setConstraintTolerance(1e-6)

        # Build Simulation with automatic platform fallback (CUDA -> OpenCL -> CPU)
        platform, plat_props, plat_name = _select_openmm_platform(args.platform)
        try:
            sim = Simulation(prmtop.topology, system, integrator, platform, plat_props)
        except Exception as exc:
            if args.platform.lower() == "auto" and plat_name != "CPU":
                print(f"[complex_md] Platform {plat_name} init failed ({exc}); falling back to CPU.", flush=True)
                from openmm import Platform
                plat_name = "CPU"
                sim = Simulation(prmtop.topology, system, integrator, Platform.getPlatformByName("CPU"))
            else:
                raise

        sim.context.setPositions(inpcrd.positions)
        if solvent_model == "explicit_tip3p" and inpcrd.boxVectors is not None:
            sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)

        print(
            f"[complex_md] OpenMM ({plat_name}, {solvent_model}): {n_total_atoms} atoms "
            f"({n_waters} TIP3P waters, {n_ions} ions) — minimizing...",
            flush=True,
        )
        sim.minimizeEnergy(maxIterations=1500)
        st_min = sim.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=(solvent_model == "explicit_tip3p"))
        e_min = float(st_min.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        pos_min_a = st_min.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        ref_rec_ca = pos_min_a[rec_ca_idx]
        ref_pep_ca = pos_min_a[pep_ca_idx]

        min_pdb = out_dir / "complex_md_minimized.pdb"
        pep_out_chain = _write_solute_only_pdb(
            prmtop.topology,
            st_min.getPositions(),
            min_pdb,
            is_cyclic=(args.peptide_topology == "cyclic"),
        )
        print(f"[complex_md] Minimized potential energy: {e_min:.1f} kJ/mol ({time.time() - t_start:.1f}s)", flush=True)

        trace = []
        md_ps = max(0.0, float(args.md_ps))
        ns_per_day = None
        if md_ps > 0.0:
            sim.context.setVelocitiesToTemperature(float(args.temperature_k) * unit.kelvin)
            total_steps = max(500, int(round(md_ps * 500.0)))  # 2 fs/step -> 500 steps/ps
            n_chunks = min(25, max(1, total_steps // 250))
            chunk_steps = max(1, total_steps // n_chunks)
            dcd_interval = max(100, chunk_steps)
            sim.reporters.append(DCDReporter(str(out_dir / "trajectory.dcd"), dcd_interval))
            sim.reporters.append(
                StateDataReporter(
                    str(out_dir / "md_log.csv"),
                    dcd_interval,
                    step=True,
                    time=True,
                    potentialEnergy=True,
                    temperature=True,
                    speed=True,
                )
            )
            t_md0 = time.time()
            for c in range(1, n_chunks + 1):
                sim.step(chunk_steps)
                st = sim.context.getState(
                    getPositions=True,
                    getEnergy=True,
                    enforcePeriodicBox=(solvent_model == "explicit_tip3p"),
                )
                pos_a = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
                e_now = float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
                rec_now = pos_a[rec_ca_idx]
                pep_now = pos_a[pep_ca_idx]
                rec_rmsd = _kabsch_rmsd(rec_now, ref_rec_ca) if len(rec_ca_idx) >= 3 else 0.0
                pep_on_rec = (
                    _superpose_and_rmsd(rec_now, ref_rec_ca, pep_now, ref_pep_ca)
                    if len(rec_ca_idx) >= 3 and len(pep_ca_idx) >= 1 else 0.0
                )
                pep_int = _kabsch_rmsd(pep_now, ref_pep_ca) if len(pep_ca_idx) >= 3 else 0.0
                ps_now = round(c * chunk_steps * 0.002, 2)
                trace.append({
                    "ps": ps_now,
                    "energy_kj_mol": round(e_now, 2),
                    "receptor_ca_rmsd_A": round(rec_rmsd, 3),
                    "peptide_pocket_rmsd_A": round(pep_on_rec, 3),
                    "peptide_internal_rmsd_A": round(pep_int, 3),
                })
                if c % max(1, n_chunks // 5) == 0 or c == n_chunks:
                    print(
                        f"  [{ps_now:6.2f} ps] E={e_now:10.1f} kJ/mol  "
                        f"rec_RMSD={rec_rmsd:.2f} A  pep_in_pocket_RMSD={pep_on_rec:.2f} A  "
                        f"({time.time() - t_start:.1f}s)",
                        flush=True,
                    )
            dt_md = max(1e-3, time.time() - t_md0)
            sim_ns = (n_chunks * chunk_steps * 0.002) / 1000.0
            ns_per_day = round((sim_ns / dt_md) * 86400.0, 1)

        st_final = sim.context.getState(
            getPositions=True,
            getEnergy=True,
            enforcePeriodicBox=(solvent_model == "explicit_tip3p"),
        )
        e_final = float(st_final.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

        # Write full solvated PDB (when explicit) AND clean water-stripped solute PDB for 3D UI
        if solvent_model == "explicit_tip3p":
            solv_pdb = out_dir / "complex_md_final_solvated.pdb"
            with open(solv_pdb, "w", encoding="utf-8") as fh:
                PDBFile.writeFile(prmtop.topology, st_final.getPositions(), fh)

        final_pdb = out_dir / "complex_md_final.pdb"
        pep_out_chain = _write_solute_only_pdb(
            prmtop.topology,
            st_final.getPositions(),
            final_pdb,
            is_cyclic=(args.peptide_topology == "cyclic"),
        )

        # Verify cyclic bond length at final frame
        cyc_bond_a = None
        if args.peptide_topology == "cyclic" and len(pep_res_list) >= 3:
            pos_f_a = st_final.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            c_idx = next((a.index for a in pep_res_list[-1].atoms() if a.name == "C"), None)
            n_idx = next((a.index for a in pep_res_list[0].atoms() if a.name == "N"), None)
            if c_idx is not None and n_idx is not None:
                cyc_bond_a = round(float(np.linalg.norm(pos_f_a[c_idx] - pos_f_a[n_idx])), 3)

        box_dims_nm = None
        if solvent_model == "explicit_tip3p" and inpcrd.boxVectors is not None:
            bv = inpcrd.boxVectors
            box_dims_nm = [
                round(float(bv[0][0].value_in_unit(unit.nanometer)), 3),
                round(float(bv[1][1].value_in_unit(unit.nanometer)), 3),
                round(float(bv[2][2].value_in_unit(unit.nanometer)), 3),
            ]

        rec_rmsds = [r["receptor_ca_rmsd_A"] for r in trace]
        pep_rmsds = [r["peptide_pocket_rmsd_A"] for r in trace]
        summary = {
            "ok": bool(math.isfinite(e_final)),
            "tleap_ok": True,
            "openmm_ok": bool(math.isfinite(e_final)),
            "solvent_model": solvent_model,
            "amber_param_source": amber_param_source,
            "platform": plat_name,
            "ns_per_day": ns_per_day,
            "n_total_atoms": n_total_atoms,
            "n_waters": n_waters,
            "n_ions": n_ions,
            "box_dims_nm": box_dims_nm,
            "peptide_topology": args.peptide_topology,
            "peptide_chain": pep_out_chain,
            "n_receptor_res": n_rec_res,
            "n_peptide_res": n_pep_res,
            "md_ps": md_ps,
            "temperature_k": float(args.temperature_k),
            "pressure_atm": float(args.pressure_atm) if solvent_model == "explicit_tip3p" else None,
            "receptor_restraint_k": k_restraint,
            "minimized_kj_mol": round(e_min, 2),
            "min_energy_kj_mol": round(e_min, 2),
            "final_energy_kj_mol": round(e_final, 2),
            "mean_receptor_rmsd_A": round(float(np.mean(rec_rmsds)), 3) if rec_rmsds else 0.0,
            "mean_peptide_pocket_rmsd_A": round(float(np.mean(pep_rmsds)), 3) if pep_rmsds else 0.0,
            "max_peptide_pocket_rmsd_A": round(float(np.max(pep_rmsds)), 3) if pep_rmsds else 0.0,
            "final_receptor_ca_rmsd_A": trace[-1]["receptor_ca_rmsd_A"] if trace else 0.0,
            "final_peptide_pocket_rmsd_A": trace[-1]["peptide_pocket_rmsd_A"] if trace else 0.0,
            "final_peptide_internal_rmsd_A": trace[-1]["peptide_internal_rmsd_A"] if trace else 0.0,
            "final_cyclic_bond_C_N_A": cyc_bond_a,
            "md_trace": trace,
            "trace": trace,
            "tleap_in": leap_in.read_text(encoding="utf-8"),
            "tleap_tail": "\n".join(log_text.splitlines()[-35:]),
            "minimized_pdb": str(min_pdb),
            "final_pdb": str(final_pdb),
            "prmtop": str(prmtop_path),
            "inpcrd": str(inpcrd_path),
            "standalone_script": str(standalone_script),
            "elapsed_s": round(time.time() - t_start, 2),
        }
        (out_dir / "complex_md_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"DONE: Complex MD ({solvent_model}/{plat_name}, {md_ps:.1f} ps) E_min={e_min:.1f} -> "
            f"E_final={e_final:.1f} kJ/mol, pep_in_pocket_RMSD={summary['final_peptide_pocket_rmsd_A']:.2f} A"
            + (f" ({ns_per_day:.1f} ns/day)" if ns_per_day else "")
            + f" in {summary['elapsed_s']}s",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
