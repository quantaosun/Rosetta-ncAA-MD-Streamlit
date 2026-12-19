#!/usr/bin/env python3
"""
HF/6-31G(d) (or def2-SVP for Z > 36) ESP driver for the ncAA RESP workflow
(GAMESS replacement).

Reads an optimized XYZ conformer, computes the HF electrostatic potential on a
4-layer Connolly solvent-accessible surface with Psi4, and writes a GAMESS
PUNCH-style .dat file that 4_parse_esp_data.py consumes unchanged.

Heavy-element safety:
  * Psi4's 6-31G* stops at Kr (Z=36). When any element has Z > 36 (e.g. Iodine
    Z=53), this driver automatically switches to def2-SVP (with ECP) unless
    --strict-basis is specified.
  * Missing elements in the Bondi VDW table fail with a clear diagnostic rather
    than an opaque KeyError.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

try:
    import psi4
except ImportError:
    sys.exit("psi4 is not importable; activate the ncaa-qm environment")

BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG

# Bondi van der Waals radii (Angstrom)
VDW = {
    "H": 1.20, "He": 1.40, "Li": 1.82, "Be": 1.53, "B": 1.92, "C": 1.70,
    "N": 1.55, "O": 1.52, "F": 1.47, "Ne": 1.54, "Na": 2.27, "Mg": 1.73,
    "Al": 1.84, "Si": 2.10, "P": 1.80, "S": 1.80, "Cl": 1.75, "Ar": 1.88,
    "K": 2.75, "Ca": 2.31, "Sc": 2.15, "Ti": 2.11, "V": 2.07, "Cr": 2.06,
    "Mn": 2.05, "Fe": 2.04, "Co": 2.00, "Ni": 1.97, "Cu": 1.96, "Zn": 2.01,
    "Ga": 1.87, "Ge": 2.11, "As": 1.85, "Se": 1.90, "Br": 1.85, "Kr": 2.02,
    "I": 1.98,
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
    """Normalize element symbol to standard IUPAC Title case (e.g. 'CL' -> 'Cl')."""
    s = sym.strip()
    return s[0].upper() + s[1:].lower() if s else ""


def read_xyz(path: str):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    nat = int(lines[0].split()[0])
    atoms = []
    coords = []
    for line in lines[2:2 + nat]:
        parts = line.split()
        atoms.append(_norm_elem(parts[0]))
        coords.append([float(x) for x in parts[1:4]])
    if len(atoms) != nat:
        raise SystemExit(f"Malformed XYZ: expected {nat} atoms, got {len(atoms)}")
    return atoms, np.asarray(coords, dtype=float)


def _lookup_vdw(atoms: list[str]) -> np.ndarray:
    norm = [_norm_elem(a) for a in atoms]
    missing = sorted({a for a in norm if a not in VDW})
    if missing:
        raise SystemExit(
            f"Unsupported element(s) missing from Bondi VDW table: {', '.join(missing)}"
        )
    return np.array([VDW[a] for a in norm], dtype=float)


def fibonacci_sphere(n: int):
    """n approximately uniform points on the unit sphere."""
    ga = math.pi * (3.0 - math.sqrt(5.0))
    k = np.arange(n, dtype=float) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    theta = ga * k
    return np.column_stack((r * np.cos(theta), r * np.sin(theta), z))


def solvent_accessible_points(atoms, coords, probe=1.4, density=1.0):
    """Single-shell solvent-accessible surface (legacy; kept for --probe)."""
    radii = _lookup_vdw(atoms) + probe
    return _union_surface(coords, radii, density)


def gamess_connolly_points(atoms, coords, vdw_scale=1.4, vdw_inc=0.2,
                           layers=4, density=1.0):
    """Multi-shell Connolly surface matching GAMESS `$PDC PTSEL=CONNOLLY`."""
    radii0 = _lookup_vdw(atoms)
    shells = []
    for k in range(layers):
        scale = vdw_scale + k * vdw_inc
        shells.append(_union_surface(coords, radii0 * scale, density))
    pts = np.vstack(shells)
    return np.unique(np.round(pts, 4), axis=0)


def _union_surface(coords, radii, density):
    """Boundary points of the union of atom-centred spheres (Angstrom)."""
    all_pts = []
    for i, (center, rad) in enumerate(zip(coords, radii)):
        n = max(200, int(4.0 * math.pi * rad * rad * density))
        sphere = fibonacci_sphere(n) * rad + center
        d = np.linalg.norm(sphere[:, None, :] - coords[None, :, :], axis=2)
        inside = (d < (radii[None, :] - 0.02))
        inside[:, i] = False
        keep = ~inside.any(axis=1)
        all_pts.append(sphere[keep])
    return np.vstack(all_pts)


def write_gamess_dat(path, atoms, coords, energy, grid_ang, esp_au):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f" E(RHF)= {energy:.10f}\n")
        fh.write(" $DATA\n")
        for a, (x, y, z) in zip(atoms, coords):
            fh.write(f"{a:2s} {ATOMIC_Z.get(a, 0):5.1f} {x:16.8f} {y:16.8f} {z:16.8f}\n")
        fh.write(" $END\n")
        fh.write("-------- START OF -MOLPLT- INPUT FILE ----------\n")
        fh.write(f" NATOMS= {len(atoms)}\n")
        for a, (x, y, z) in zip(atoms, coords):
            fh.write(f"{a:2s} {x:16.8f} {y:16.8f} {z:16.8f}\n")
        fh.write("-------- END OF -MOLPLT- INPUT FILE ----------\n")
        fh.write(" ELECTROSTATIC POTENTIAL, IPT,X,Y,Z,ELPOTT\n")
        fh.write(f" TOTAL NUMBER OF GRID POINTS NPT= {len(grid_ang)}\n")
        for i, ((x, y, z), pot) in enumerate(zip(grid_ang, esp_au), 1):
            fh.write(
                f"{i:8d} {x * ANG_TO_BOHR:16.8f} {y * ANG_TO_BOHR:16.8f} "
                f"{z * ANG_TO_BOHR:16.8f} {pot:16.8E}\n"
            )
        fh.write(" POPULATION ANALYSIS\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--out", default=None, help="output .dat path")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="Psi4 threads (0 = all)")
    ap.add_argument("--memory", default="4 GB")
    ap.add_argument("--probe", type=float, default=None,
                    help="legacy single-shell mode: radius = vdW + probe (A)")
    ap.add_argument("--vdw-scale", type=float, default=1.4)
    ap.add_argument("--vdw-inc", type=float, default=0.2)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--basis", default="6-31G*")
    ap.add_argument("--strict-basis", action="store_true",
                    help="do not auto-switch 6-31G* -> def2-SVP for Z > 36")
    ap.add_argument("--scf-type", default="df")
    args = ap.parse_args()

    out = args.out or os.path.splitext(args.xyz)[0] + ".esp.dat"
    atoms, coords = read_xyz(args.xyz)
    _lookup_vdw(atoms)  # fail early before SCF

    max_z = max((ATOMIC_Z.get(a, 0) for a in atoms), default=1)
    basis = args.basis
    if max_z > 36 and "6-31G" in basis.upper():
        if args.strict_basis:
            raise SystemExit(
                f"Basis {basis} does not support element Z={max_z} (>36); "
                "use --basis def2-SVP"
            )
        print(
            f"WARNING: Psi4 {basis} does not cover Z={max_z}; auto-switching to def2-SVP",
            file=sys.stderr,
        )
        basis = "def2-SVP"

    if args.threads:
        psi4.core.set_num_threads(args.threads)
    psi4.set_memory(args.memory)
    psi4.set_output_file(os.path.splitext(out)[0] + ".psi4.out", False)

    body = "\n".join(
        f"{a} {x:.8f} {y:.8f} {z:.8f}" for a, (x, y, z) in zip(atoms, coords)
    )
    mol = psi4.geometry(
        f"{args.charge} {args.mult}\n{body}\nsymmetry c1\nno_reorient\nno_com"
    )
    psi4.set_options({
        "basis": basis,
        "scf_type": args.scf_type,
        "reference": "rhf" if args.mult == 1 else "uhf",
        "e_convergence": 1e-8,
        "d_convergence": 1e-8,
    })

    energy, wfn = psi4.energy("SCF", molecule=mol, return_wfn=True)

    if args.probe is not None:
        grid = solvent_accessible_points(
            atoms, coords, probe=args.probe, density=args.density
        )
    else:
        grid = gamess_connolly_points(
            atoms, coords, vdw_scale=args.vdw_scale, vdw_inc=args.vdw_inc,
            layers=args.layers, density=args.density,
        )
    if len(grid) == 0:
        raise SystemExit("Surface generation produced no points")

    esp = np.asarray(
        psi4.core.ESPPropCalc(wfn).compute_esp_over_grid_in_memory(
            psi4.core.Matrix.from_array(grid)
        ),
        dtype=float,
    ).ravel()
    if len(esp) != len(grid):
        raise SystemExit(f"ESP length {len(esp)} != grid length {len(grid)}")

    write_gamess_dat(out, atoms, coords, energy, grid, esp)
    print(f"E(HF/{basis}) = {energy:.10f} Ha")
    print(f"ESP points        = {len(grid)}")
    print(f"Wrote             = {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
