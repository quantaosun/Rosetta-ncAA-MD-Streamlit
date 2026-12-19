#!/usr/bin/env python3
"""
RDKit fallback for the BCL::Conf conformer step of the ncAA workflow.

BCL is Linux-only and its path in 1_generate_ncaa_conformers.sh is hardcoded
to the authors' cluster. This adapter reproduces the same stage contract:

    input:  <tag>.min.sdf   (Ace-ncAA-NMe, 3D, minimized)
    output: <tag>.confs.sdf (up to N clustered minimized conformers)

Protocol mirrored from the paper/BCL settings:
  * backbone N, CA, C, O held at their input coordinates during embedding
  * ETKDGv3 + MMFF94s minimization with positional restraints on that frame
    (automatically falls back to UFF when MMFF94s lacks parameters, e.g. B/Se)
  * conformers clustered by heavy-atom RMSD at 0.25 A, lowest energy kept

Atom-name -> index mapping is read from <tag>_atom_mapping.csv produced by
ncaa_generate_prototype.py. If absent, --backbone-indices must be supplied.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.ML.Cluster import Butina


def read_backbone_indices(mol, tag, mapping_csv=None, explicit=None):
    """Return [N, CA, C, O] 0-based indices for α-AAs, or None for non-α backbone linkers (no CA)."""
    if explicit:
        idx = [int(x) for x in explicit.split(",")]
        if len(idx) != 4:
            raise SystemExit("--backbone-indices needs four comma-separated 0-based indices")
        return idx
    if mapping_csv is None:
        candidates = [f"{tag}_atom_mapping.csv"]
        base = tag
        for suffix in (".min", ".cst_min", ".confs"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                candidates.append(f"{base}_atom_mapping.csv")
        mapping_csv = next((p for p in candidates if os.path.exists(p)), candidates[0])
    if os.path.exists(mapping_csv):
        wanted = {"N": None, "CA": None, "C": None, "O": None}
        with open(mapping_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("pdb_name") or "").strip()
                if name in wanted and wanted[name] is None:
                    if "sdf_0_indexed" in row and row["sdf_0_indexed"] != "":
                        wanted[name] = int(row["sdf_0_indexed"])
                    elif "sdf_1_indexed" in row and row["sdf_1_indexed"] != "":
                        wanted[name] = int(row["sdf_1_indexed"]) - 1
        if all(v is not None for v in wanted.values()):
            return [wanted[k] for k in ("N", "CA", "C", "O")]
        # Non-α backbone linker: has N, C, O termini without an α-carbon CA -> free conformer search
        if wanted["N"] is not None and wanted["C"] is not None and wanted["O"] is not None and wanted["CA"] is None:
            return None
    raise SystemExit(
        f"Could not find N/CA/C/O in {mapping_csv}; pass --backbone-indices"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_sdf")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--num-conformers", type=int, default=50,
                    help="number of clustered conformers to keep (default 50)")
    ap.add_argument("--embed-attempts", type=int, default=400,
                    help="ETKDG embeddings attempted before pruning (default 400)")
    ap.add_argument("--rms-thresh", type=float, default=0.25,
                    help="heavy-atom RMSD clustering threshold in A (default 0.25)")
    ap.add_argument("--backbone-indices", default=None,
                    help="four 0-based SDF indices: N,CA,C,O")
    ap.add_argument("--mapping-csv", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--restraint-force", type=float, default=100.0,
                    help="kcal/mol/A^2 positional restraint on backbone (default 100)")
    ap.add_argument("--backbone-rms-tol", type=float, default=0.10,
                    help="max aligned N/CA/C/O RMSD for a usable conformer (default 0.10 A)")
    args = ap.parse_args()

    tag = args.tag or os.path.splitext(os.path.basename(args.input_sdf))[0]
    mol = Chem.MolFromMolFile(args.input_sdf, removeHs=False)
    if mol is None:
        raise SystemExit(f"Could not read {args.input_sdf}")
    if mol.GetNumConformers() == 0:
        raise SystemExit("Input has no 3D conformer; run the MM step first")

    bb = read_backbone_indices(mol, tag, args.mapping_csv, args.backbone_indices)
    conf = mol.GetConformer()

    params = AllChem.ETKDGv3()
    params.randomSeed = args.seed
    params.enforceChirality = True
    params.useSmallRingTorsions = True
    params.pruneRmsThresh = -1.0  # cluster ourselves after minimization
    params.numThreads = 0

    if bb is not None:
        coord_map = {i: conf.GetAtomPosition(i) for i in bb}
        if hasattr(params, "SetCoordMap"):
            params.SetCoordMap(coord_map)
        else:  # RDKit <= 2024
            params.coordMap = coord_map
            params.useFixedEmbedding = True
        n_attempts = args.embed_attempts
    else:
        # Non-α backbone linker: free unrestrained ETKDGv3 conformer sampling
        params.useRandomCoords = True
        n_attempts = min(args.embed_attempts, max(30, args.num_conformers * 10))

    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_attempts, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_attempts, params=params))
    if not cids:
        raise SystemExit("ETKDG failed to embed any conformer")

    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    use_uff = props is None
    if use_uff:
        print(
            "WARNING: MMFF94s parameters unavailable for this molecule; "
            "falling back to UFF for conformer minimization.",
            file=sys.stderr,
        )
        if not AllChem.UFFHasAllMoleculeParams(mol):
            raise SystemExit("Neither MMFF94s nor UFF parameters are available for this molecule")

    ff_name = "UFF" if use_uff else "MMFF94s"
    energies = []
    ref = Chem.Mol(mol)  # original backbone frame
    atom_map = [(i, i) for i in bb] if bb is not None else None
    for cid in cids:
        if use_uff:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            if ff is None:
                continue
            if bb is not None:
                for i in bb:
                    ff.UFFAddPositionConstraint(i, 0.0, args.restraint_force)
        else:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            if ff is None:
                continue
            if bb is not None:
                for i in bb:
                    ff.MMFFAddPositionConstraint(i, 0.0, args.restraint_force)
        ff.Minimize(maxIts=2000, energyTol=1e-8, forceTol=1e-8)
        energy = ff.CalcEnergy()  # must be read before AlignMol moves the conformer
        if atom_map is not None:
            bb_rms = rdMolAlign.AlignMol(
                mol, ref, prbCid=cid, atomMap=atom_map, maxIters=200
            )
        else:
            bb_rms = 0.0
        energies.append((energy, cid, bb_rms))

    energies.sort(key=lambda x: x[0])
    if not energies:
        raise SystemExit(f"{ff_name} minimization failed for every conformer")

    kept = [(e, cid) for e, cid, bb_rms in energies if bb_rms <= args.backbone_rms_tol]
    if not kept:
        best_rms = min(x[2] for x in energies)
        raise SystemExit(
            f"No conformer kept a backbone RMSD <= {args.backbone_rms_tol} A "
            f"(best observed: {best_rms:.3f} A); increase --embed-attempts or "
            "relax --backbone-rms-tol"
        )

    if len(kept) > 1:
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        rms = []
        for i in range(1, len(kept)):
            for j in range(i):
                rms.append(
                    AllChem.GetConformerRMS(
                        mol, kept[i][1], kept[j][1], atomIds=heavy, prealigned=(bb is not None)
                    )
                )
        clusters = Butina.ClusterData(
            rms, len(kept), args.rms_thresh, isDistData=True, reordering=False
        )
        reps = []
        for cl in clusters:
            best = min(cl, key=lambda j: kept[j][0])
            reps.append(kept[best])
        reps.sort(key=lambda x: x[0])
    else:
        reps = kept

    reps = reps[: args.num_conformers]

    out = f"{tag}.confs.sdf"
    writer = Chem.SDWriter(out)
    for rank, (e, cid) in enumerate(reps, 1):
        src = mol.GetConformer(cid)
        conf_new = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf_new.SetAtomPosition(i, src.GetAtomPosition(i))
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(conf_new, assignId=True)
        m.SetProp("_Name", f"{tag}_conf{rank:04d}")
        m.SetProp(f"{ff_name}_Energy_kcal_mol", f"{e:.6f}")
        m.SetProp("MM_ForceField", ff_name)
        writer.write(m)
    writer.close()

    print(f"Force field: {ff_name}")
    print(f"Embedded {len(cids)} conformers; kept {len(kept)} with intact backbone")
    print(f"Clustered to {len(reps)} representatives at {args.rms_thresh} A RMSD")
    print(f"Wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
