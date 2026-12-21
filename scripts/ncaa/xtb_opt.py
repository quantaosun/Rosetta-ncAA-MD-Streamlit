#!/usr/bin/env python3
"""Fast semi-empirical geometry optimization of one ncAA conformer with GFN2-xTB.

Drop-in fast geometry optimizer for Step 1 ("Fast QM-RESP") paired with exact
Psi4 HF/6-31G* (or def2-SVP for Z > 36) single-point ESP + multi-conformer
cap-constrained PyRESP.

Element scope:
  * GFN2-xTB supports Z = 1..86 (H through Rn, including B, C, N, O, F, Si, P,
    S, Cl, Se, Br, I).
  * Downstream Psi4 ESP (psi4_esp.py) uses HF/6-31G* for Z <= 36 (H..Kr) and
    auto-switches to def2-SVP for I (Z = 53). Any element outside Z = 1..86
    fails closed immediately.

Safety guarantees (matching psi4_opt.py):
  * Runs each conformer in an isolated temporary directory so parallel jobs
    never collide on xtbopt.xyz / xtbrestart.
  * Checks post-optimization covalent bond connectivity against the input XYZ
    to detect intramolecular proton transfers or bond cleavage.
  * Emits identical companion files: <base>.opt.xyz, <base>.opt.e, and
    <base>.opt.meta.json.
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
from pathlib import Path

COV_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Se": 1.20, "Br": 1.20,
    "I": 1.39,
}

# GFN2-xTB supports Z = 1..86; list all standard symbols up to Rn.
_ELEMENTS_1_86 = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]
ATOMIC_Z = {sym: idx + 1 for idx, sym in enumerate(_ELEMENTS_1_86)}


def _norm_elem(sym: str) -> str:
    s = sym.strip()
    return s[0].upper() + s[1:].lower() if s else ""


def read_xyz(path: str) -> tuple[list[str], list[list[float]]]:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    nat = int(lines[0].split()[0])
    atoms: list[str] = []
    coords: list[list[float]] = []
    for line in lines[2:2 + nat]:
        p = line.split()
        atoms.append(_norm_elem(p[0]))
        coords.append([float(x) for x in p[1:4]])
    if len(atoms) != nat:
        raise SystemExit(f"Malformed XYZ {path}: expected {nat} atoms, got {len(atoms)}")
    return atoms, coords


def infer_bond_set(
    atoms: list[str], coords: list[list[float]], scale: float = 1.25
) -> set[tuple[int, int]]:
    bonds: set[tuple[int, int]] = set()
    n = len(atoms)
    for i in range(n):
        ri = COV_RADII.get(atoms[i], 0.90)
        xi, yi, zi = coords[i]
        for j in range(i + 1, n):
            rj = COV_RADII.get(atoms[j], 0.90)
            xj, yj, zj = coords[j]
            d = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2)
            if 0.4 < d <= (ri + rj) * scale:
                bonds.add((i, j))
    return bonds


def resolve_xtb_bin(explicit: str | None = None) -> str:
    if explicit and Path(explicit).is_file():
        return str(Path(explicit).resolve())
    beside_py = Path(sys.executable).with_name("xtb")
    if beside_py.is_file():
        return str(beside_py)
    found = shutil.which("xtb")
    if found:
        return found
    raise SystemExit(
        "xtb binary not found. Install it into your ncaa-qm environment with: "
        "conda install -n ncaa-qm -c conda-forge xtb"
    )


def parse_xtb_energy(opt_xyz_path: Path, stdout: str) -> float:
    if opt_xyz_path.is_file():
        lines = opt_xyz_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) >= 2:
            m = re.search(r"energy:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", lines[1])
            if m:
                return float(m.group(1))
    matches = re.findall(
        r"TOTAL ENERGY\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+Eh", stdout
    )
    if matches:
        return float(matches[-1])
    raise RuntimeError("Could not parse GFN2-xTB total energy from xtbopt.xyz or stdout.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize one ncAA conformer with GFN2-xTB.")
    ap.add_argument("xyz")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gfn", type=int, default=2, choices=[1, 2])
    ap.add_argument("--opt-level", default="normal",
                    choices=["crude", "sloppy", "loose", "lax", "normal", "tight", "vtight", "extreme"])
    ap.add_argument("--opt-engine", default="auto",
                    choices=["auto", "rf", "inertial", "lbfgs"],
                    help="xTB geometry optimizer engine ('auto' uses 'inertial' on macOS to avoid "
                         "conda-forge xtb 6.8 ancopt LAPACK NaN bug, and 'rf' with 'inertial' fallback on Linux)")
    ap.add_argument("--alpb", default="none",
                    help="Optional ALPB implicit solvent (e.g. 'water' or 'none')")
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--xtb-bin", default=None)
    ap.add_argument("--allow-unconverged", action="store_true")
    ap.add_argument("--allow-connectivity-change", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    in_path = Path(args.xyz).resolve()
    base = os.path.splitext(str(in_path))[0]
    out = args.out or (base + ".opt.xyz")
    meta_out = base + ".opt.meta.json"

    atoms, coords = read_xyz(str(in_path))
    unsupported = sorted({a for a in atoms if a not in ATOMIC_Z})
    if unsupported:
        raise SystemExit(
            f"{args.xyz}: GFN2-xTB only supports elements Z=1..86; "
            f"unsupported element(s): {', '.join(unsupported)}"
        )

    xtb_bin = resolve_xtb_bin(args.xtb_bin)
    uhf = max(0, int(args.mult) - 1)
    basis_label = f"GFN{args.gfn}-xTB" + (f" (ALPB {args.alpb})" if args.alpb.lower() != "none" else "")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, int(args.threads)))
    env["MKL_NUM_THREADS"] = str(max(1, int(args.threads)))
    env["OPENBLAS_NUM_THREADS"] = str(max(1, int(args.threads)))
    env.setdefault("OMP_STACKSIZE", "2G")

    def _run_xtb_engine(engine: str) -> tuple[subprocess.CompletedProcess, str, bool, list[str], list[list[float]], float | None]:
        cycles = max(int(args.maxiter), 500) if engine == "inertial" else int(args.maxiter)
        with tempfile.TemporaryDirectory(prefix=f"ncaa_xtb_{engine}_") as tmp:
            tmp_dir = Path(tmp)
            local_in = tmp_dir / "input.xyz"
            shutil.copy2(in_path, local_in)
            inp_file = tmp_dir / "xtb_opt.inp"
            inp_file.write_text(f"$opt\n  engine={engine}\n$end\n", encoding="utf-8")

            cmd = [
                xtb_bin,
                local_in.name,
                "--opt", args.opt_level,
                "--gfn", str(args.gfn),
                "--chrg", str(args.charge),
                "--uhf", str(uhf),
                "--cycles", str(cycles),
                "--parallel", str(max(1, int(args.threads))),
                "--input", inp_file.name,
            ]
            if args.alpb and args.alpb.lower() != "none":
                cmd += ["--alpb", args.alpb]

            proc = subprocess.run(cmd, cwd=str(tmp_dir), env=env, text=True, capture_output=True)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            opt_xyz_tmp = tmp_dir / "xtbopt.xyz"
            converged = (proc.returncode == 0) and ("GEOMETRY OPTIMIZATION CONVERGED" in combined)
            if opt_xyz_tmp.is_file() and opt_xyz_tmp.stat().st_size > 0:
                oa, oc = read_xyz(str(opt_xyz_tmp))
                en = parse_xtb_energy(opt_xyz_tmp, combined)
                return proc, combined, converged, oa, oc, en
            return proc, combined, False, [], [], None

    if args.opt_engine == "auto":
        engines_to_try = ["inertial"] if sys.platform == "darwin" else ["rf", "inertial"]
    else:
        engines_to_try = [args.opt_engine]

    used_engine = engines_to_try[0]
    proc, combined, converged, opt_atoms, opt_coords, energy = _run_xtb_engine(used_engine)
    if (not converged or energy is None) and len(engines_to_try) > 1:
        used_engine = engines_to_try[1]
        proc, combined, converged, opt_atoms, opt_coords, energy = _run_xtb_engine(used_engine)

    Path(base + ".opt.xtb.out").write_text(combined, encoding="utf-8")

    if not opt_coords or energy is None:
        meta = {
            "input": args.xyz,
            "optimizer": f"gfn{args.gfn}-xtb ({used_engine})",
            "basis": basis_label,
            "charge": args.charge,
            "mult": args.mult,
            "converged": False,
            "error": f"xtb exited with code {proc.returncode} and produced no xtbopt.xyz",
        }
        Path(meta_out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tail = "\n".join(combined.splitlines()[-20:])
        raise SystemExit(f"{args.xyz}: GFN{args.gfn}-xTB failed (rc={proc.returncode}):\n{tail}")

    if not converged and not args.allow_unconverged:
        meta = {
            "input": args.xyz,
            "optimizer": f"gfn{args.gfn}-xtb ({used_engine})",
            "basis": basis_label,
            "charge": args.charge,
            "mult": args.mult,
            "converged": False,
            "error": f"xtb geometry optimization did not converge (rc={proc.returncode})",
        }
        Path(meta_out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        raise SystemExit(
            f"{args.xyz}: GFN{args.gfn}-xTB optimization did not converge (rc={proc.returncode}). "
            "Re-run with --maxiter or pass --allow-unconverged to accept."
        )

    if opt_atoms != atoms:
        raise SystemExit(f"{args.xyz}: atom ordering changed unexpectedly during xTB optimization.")

    bonds_before = infer_bond_set(atoms, coords)
    bonds_after = infer_bond_set(atoms, opt_coords)
    broken = sorted(bonds_before - bonds_after)
    formed = sorted(bonds_after - bonds_before)
    connectivity_preserved = (len(broken) == 0 and len(formed) == 0)

    meta = {
        "input": args.xyz,
        "output": out,
        "optimizer": f"gfn{args.gfn}-xtb",
        "basis": basis_label,
        "charge": args.charge,
        "mult": args.mult,
        "energy_ha": float(energy),
        "converged": converged,
        "connectivity_preserved": connectivity_preserved,
        "bonds_broken": [[i, j, f"{atoms[i]}-{atoms[j]}"] for i, j in broken],
        "bonds_formed": [[i, j, f"{atoms[i]}-{atoms[j]}"] for i, j in formed],
    }
    Path(meta_out).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not connectivity_preserved and not args.allow_connectivity_change:
        raise SystemExit(
            f"{args.xyz}: post-xTB connectivity changed (possible proton transfer or bond cleavage): "
            f"broken={meta['bonds_broken']}, formed={meta['bonds_formed']}. Inspect {meta_out}."
        )

    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"{len(atoms)}\n")
        fh.write(f"E_GFN{args.gfn}_xTB = {energy:.10f} Ha\n")
        for a, (x, y, z) in zip(atoms, opt_coords):
            fh.write(f"{a:<2s} {x:16.10f} {y:16.10f} {z:16.10f}\n")
    with open(base + ".opt.e", "w", encoding="utf-8") as fh:
        fh.write(f"{energy:.12f}\n")

    print(
        f"{args.xyz}: E_GFN{args.gfn}-xTB = {energy:.10f} Ha (converged={converged}, "
        f"connectivity_ok={connectivity_preserved}) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
