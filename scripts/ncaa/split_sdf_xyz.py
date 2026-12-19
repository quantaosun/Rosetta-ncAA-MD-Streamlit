#!/usr/bin/env python3
"""Split a multi-conformer SDF into one XYZ file per conformer.

The paper's 2a_minimize_ncaa_qm.sh uses Open Babel to make GAMESS inputs.  Our
Psi4 adapters take plain XYZ, so this keeps that contract with RDKit and with
stable, zero-padded file names (conf0001.xyz, ...).  Atom order is preserved.

Usage:
  split_sdf_xyz.py <conformers.sdf> <out_dir> [--prefix conf]
"""

import argparse
from pathlib import Path

from rdkit import Chem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sdf")
    ap.add_argument("outdir")
    ap.add_argument("--prefix", default="conf")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    supplier = Chem.SDMolSupplier(args.sdf, removeHs=False, sanitize=False)
    n = 0
    rows = []
    for i, mol in enumerate(supplier, start=1):
        if mol is None:
            raise SystemExit(f"{args.sdf}: could not read conformer {i}")
        if mol.GetNumConformers() == 0:
            raise SystemExit(f"{args.sdf}: conformer {i} has no coordinates")
        conf = mol.GetConformer()
        path = outdir / f"{args.prefix}{i:04d}.xyz"
        title = mol.GetProp("_Name") if mol.HasProp("_Name") else path.stem
        with open(path, "w") as fh:
            fh.write(f"{mol.GetNumAtoms()}\n{title}\n")
            for atom in mol.GetAtoms():
                p = conf.GetAtomPosition(atom.GetIdx())
                fh.write(f"{atom.GetSymbol():2s} {p.x:14.8f} {p.y:14.8f} "
                         f"{p.z:14.8f}\n")
        n += 1
        rows.append((i, path.name, mol.GetNumAtoms()))

    print(f"Wrote {n} XYZ files to {outdir}")
    for i, name, na in rows[:5]:
        print(f"  {i:4d}  {name}  ({na} atoms)")
    if n > 5:
        print(f"  ... {n - 5} more")


if __name__ == "__main__":
    main()
