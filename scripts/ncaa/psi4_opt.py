#!/usr/bin/env python3
"""Geometry optimization of one ncAA conformer with Psi4.

The paper (Wijesiri & Brown 2025) optimizes conformers with GAMESS HF-3C,
which is HF/3-21G plus D3 dispersion and a gCP counterpoise correction.
HF-3C is unavailable here (no working ``gcp``), so this adapter defaults to
HF/3-21G (auto-switching to def2-SVP for heavy elements with Z > 36 if 6-31G*
is requested) and leaves the ESP calculation to ``psi4_esp.py``.

Safety guarantees:
  * Catches only Psi4's OptimizationConvergenceError and FAILS non-zero by
    default unless ``--allow-unconverged`` is passed explicitly.
  * Checks post-optimization covalent bond connectivity against the input XYZ
    to detect gas-phase intramolecular proton transfers or bond cleavage.
  * Emits a companion ``.opt.meta.json`` recording convergence status,
    connectivity preservation, basis, charge, multiplicity, and energy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import psi4

# Approximate single-bond covalent radii (Angstrom) for post-QM bond-graph audit.
COV_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Se": 1.20, "Br": 1.20,
    "I": 1.39,
}
ATOMIC_Z = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
    "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22,
    "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29,
    "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "I": 53,
}


def _norm_elem(sym: str) -> str:
    s = sym.strip()
    return s[0].upper() + s[1:].lower() if s else ""


def read_xyz(path: str):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    nat = int(lines[0].split()[0])
    atoms, coords = [], []
    for line in lines[2:2 + nat]:
        p = line.split()
        atoms.append(_norm_elem(p[0]))
        coords.append([float(x) for x in p[1:4]])
    return atoms, coords


def infer_bond_set(atoms: list[str], coords: list[list[float]], scale: float = 1.25) -> set[tuple[int, int]]:
    """Infer covalent bond graph from Cartesian coordinates via covalent radii."""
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


def parse_psi4_xyz_string(xyz_str: str) -> list[list[float]]:
    coords = []
    for line in xyz_str.splitlines()[1:]:
        p = line.split()
        if len(p) >= 4:
            coords.append([float(x) for x in p[1:4]])
    return coords


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory", default="3 GB")
    ap.add_argument("--basis", default="3-21G",
                    help="geometry-optimization basis (default 3-21G, the "
                         "HF-3C electronic level); ESP is run separately by psi4_esp.py")
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--convergence", default="gau",
                    help="optking g_convergence keyword (gau, gau_tight, ...)")
    ap.add_argument("--allow-unconverged", action="store_true",
                    help="keep the final geometry if OptimizationConvergenceError occurs")
    ap.add_argument("--allow-connectivity-change", action="store_true",
                    help="do not fail if gas-phase proton transfer / bond change is detected")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = os.path.splitext(args.xyz)[0]
    out = args.out or base + ".opt.xyz"
    meta_out = base + ".opt.meta.json"
    atoms, coords = read_xyz(args.xyz)

    max_z = max((ATOMIC_Z.get(a, 0) for a in atoms), default=1)
    basis = args.basis
    if max_z > 36 and "6-31G" in basis.upper():
        print(
            f"WARNING: {basis} does not cover Z={max_z}; auto-switching to def2-SVP",
            file=sys.stderr,
        )
        basis = "def2-SVP"

    psi4.core.set_num_threads(args.threads)
    psi4.set_memory(args.memory)
    psi4.set_output_file(base + ".opt.psi4.out", False)

    body = "\n".join(
        f"{a} {x:.8f} {y:.8f} {z:.8f}" for a, (x, y, z) in zip(atoms, coords)
    )
    mol = psi4.geometry(
        f"{args.charge} {args.mult}\n{body}\nsymmetry c1\nno_reorient\nno_com"
    )
    psi4.set_options({
        "basis": basis,
        "scf_type": "df",
        "reference": "rhf" if args.mult == 1 else "uhf",
        "e_convergence": 1e-8,
        "d_convergence": 1e-8,
        "geom_maxiter": args.maxiter,
        "g_convergence": args.convergence,
    })

    converged = True
    conv_exc_cls = getattr(psi4, "OptimizationConvergenceError", ())
    try:
        energy, wfn = psi4.optimize("SCF", molecule=mol, return_wfn=True)
    except Exception as exc:
        is_opt_conv = (
            (isinstance(conv_exc_cls, type) and isinstance(exc, conv_exc_cls))
            or exc.__class__.__name__ == "OptimizationConvergenceError"
        )
        if not is_opt_conv:
            raise
        converged = False
        if not args.allow_unconverged:
            meta = {
                "input": args.xyz,
                "converged": False,
                "error": str(exc),
                "basis": basis,
                "charge": args.charge,
                "mult": args.mult,
            }
            with open(meta_out, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
            raise SystemExit(
                f"{args.xyz}: geometry optimization did not converge ({exc}). "
                "Re-run with --maxiter or pass --allow-unconverged to accept."
            )
        print(
            f"WARNING: {args.xyz}: optimization did not converge ({exc}); "
            "keeping final geometry due to --allow-unconverged",
            file=sys.stderr,
        )
        energy, wfn = psi4.energy("SCF", molecule=mol, return_wfn=True)

    xyz_str = wfn.molecule().save_string_xyz()
    opt_coords = parse_psi4_xyz_string(xyz_str)
    bonds_before = infer_bond_set(atoms, coords)
    bonds_after = infer_bond_set(atoms, opt_coords)
    broken = sorted(bonds_before - bonds_after)
    formed = sorted(bonds_after - bonds_before)
    connectivity_preserved = (len(broken) == 0 and len(formed) == 0)

    meta = {
        "input": args.xyz,
        "output": out,
        "basis": basis,
        "charge": args.charge,
        "mult": args.mult,
        "energy_ha": float(energy),
        "converged": converged,
        "connectivity_preserved": connectivity_preserved,
        "bonds_broken": [[i, j, f"{atoms[i]}-{atoms[j]}"] for i, j in broken],
        "bonds_formed": [[i, j, f"{atoms[i]}-{atoms[j]}"] for i, j in formed],
    }
    with open(meta_out, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    if not connectivity_preserved and not args.allow_connectivity_change:
        raise SystemExit(
            f"{args.xyz}: post-QM connectivity changed (possible gas-phase proton "
            f"transfer or bond cleavage): broken={meta['bonds_broken']}, "
            f"formed={meta['bonds_formed']}. Inspect {meta_out}."
        )

    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"{len(atoms)}\n")
        fh.write(f"E_HF_{basis} = {energy:.10f} Ha\n")
        for a, (x, y, z) in zip(atoms, opt_coords):
            fh.write(f"{a:<2s} {x:16.10f} {y:16.10f} {z:16.10f}\n")
    with open(base + ".opt.e", "w", encoding="utf-8") as fh:
        fh.write(f"{energy:.12f}\n")

    print(
        f"{args.xyz}: E = {energy:.10f} Ha (converged={converged}, "
        f"connectivity_ok={connectivity_preserved}) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
