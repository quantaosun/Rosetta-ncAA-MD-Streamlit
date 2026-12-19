#!/usr/bin/env python3
"""
Generate a Rosetta `PDB_ROTAMERS` multi-conformer library from a clustered
Ace-ncAA-NMe conformer SDF (`<TAG>.confs.sdf`) for arbitrary ncAA side chains.

Why this exists
---------------
When an ncAA has no compatible canonical parent (or carries extra chi angles /
flexible saturated rings whose puckers cannot be sampled by CHI torsions),
leaving `ROTAMER_AA` unset leaves Rosetta's packer with `rotamer_library_specification()
== None` (single static conformer).

This script extracts only the cap-free residue atoms matching `<TAG>.params`,
renames them to the exact AMBER/Rosetta PDB atom names, writes a valid fixed-
width multi-MODEL PDB (`<TAG>_rotamers.pdb`), and optionally updates `<TAG>.params`
with `PDB_ROTAMERS <TAG>_rotamers.pdb` (removing any incompatible `ROTAMER_AA`).

Verified with PyRosetta 2026.47 (`PDBRotamerLibrarySpecification` +
`PackRotamersMover`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from rename_rosetta_params_atoms import fix_amber_name, format_params_atom_name  # noqa: E402


def _read_params_atom_order(params_path: Path) -> list[str]:
    names = []
    for line in params_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ATOM "):
            p = line.split()
            if len(p) >= 2:
                names.append(p[1])
    if not names:
        raise ValueError(f"No ATOM records found in {params_path}")
    return names


def _read_sdf_pdb_names(sdf_path: Path) -> list[str]:
    text = sdf_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r">\s*<PDBAtomNames>[^\n]*\n([^\n]+)", text)
    if not m:
        raise ValueError(f"{sdf_path}: missing <PDBAtomNames> property")
    return [fix_amber_name(n.strip()) for n in m.group(1).split(",")]


def generate_pdb_rotamers(
    confs_sdf: Path | str,
    prototype_sdf: Path | str,
    params_path: Path | str,
    out_pdb: Path | str,
    res_name: str,
    max_rotamers: int = 50,
    attach_to_params: bool = False,
) -> dict:
    """Write `<TAG>_rotamers.pdb` containing cap-free residue conformers."""
    confs_sdf = Path(confs_sdf)
    prototype_sdf = Path(prototype_sdf)
    params_path = Path(params_path)
    out_pdb = Path(out_pdb)

    params_atoms = _read_params_atom_order(params_path)
    sdf_names = _read_sdf_pdb_names(prototype_sdf)
    name_to_idx = {n: i for i, n in enumerate(sdf_names)}

    missing = [a for a in params_atoms if a not in name_to_idx]
    if missing:
        raise ValueError(
            f"Params atoms missing from prototype SDF PDBAtomNames: {', '.join(missing)}"
        )

    supplier = Chem.SDMolSupplier(str(confs_sdf), removeHs=False, sanitize=False)
    mols = [m for m in supplier if m is not None and m.GetNumConformers() > 0][:max_rotamers]
    if not mols:
        raise ValueError(f"No valid 3D conformers found in {confs_sdf}")

    models: list[str] = []
    for model_idx, mol in enumerate(mols, start=1):
        if mol.GetNumAtoms() != len(sdf_names):
            raise ValueError(
                f"Conformer {model_idx} has {mol.GetNumAtoms()} atoms, "
                f"expected {len(sdf_names)}"
            )
        conf = mol.GetConformer()
        lines = [f"MODEL     {model_idx:4d}"]
        for serial, atom_name in enumerate(params_atoms, start=1):
            idx = name_to_idx[atom_name]
            atom = mol.GetAtomWithIdx(idx)
            pos = conf.GetAtomPosition(idx)
            pdb_atom = format_params_atom_name(atom_name)
            el = atom.GetSymbol().upper()
            # Strictly standard fixed-width PDB ATOM record (blank altLoc col 17).
            lines.append(
                f"ATOM  {serial:5d} {pdb_atom:4s} {res_name:>3s} A   1    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00          {el:>2s}"
            )
        lines.append("ENDMDL")
        models.append("\n".join(lines))

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(models) + "\n", encoding="utf-8")

    if attach_to_params:
        p_lines = [
            l for l in params_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if not l.startswith(("ROTAMER_AA ", "PDB_ROTAMERS "))
        ]
        p_lines.append(f"PDB_ROTAMERS {out_pdb.name}")
        params_path.write_text("\n".join(p_lines) + "\n", encoding="utf-8")

    return {
        "rotamers_pdb": str(out_pdb),
        "n_rotamers": len(mols),
        "natoms": len(params_atoms),
        "attached": attach_to_params,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--confs-sdf", required=True)
    ap.add_argument("--prototype-sdf", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res-name", required=True)
    ap.add_argument("--max-rotamers", type=int, default=50)
    ap.add_argument("--attach", action="store_true")
    args = ap.parse_args(argv)

    info = generate_pdb_rotamers(
        confs_sdf=args.confs_sdf,
        prototype_sdf=args.prototype_sdf,
        params_path=args.params,
        out_pdb=args.out,
        res_name=args.res_name,
        max_rotamers=args.max_rotamers,
        attach_to_params=args.attach,
    )
    print(f"Wrote {info['n_rotamers']} rotamers ({info['natoms']} atoms) -> {info['rotamers_pdb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
