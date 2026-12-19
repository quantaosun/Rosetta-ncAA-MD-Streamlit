# Reusable ncAA parameter sets

Each subdirectory is one parameterized non-canonical amino acid, produced by
`scripts/ncaa/ncaa_pipeline.py` from the Wijesiri & Brown (2025) workflow. It
contains both sides of the Rosetta/AMBER definition, generated from one
prototype SDF so the atom names, order, and connectivity match.

```
params/ncaa/<TAG>/
  <TAG>.params                 Rosetta polymer params (PDB/AMBER names)
  <TAG>_amber.prepin           ff14SB-typed residue template
  <TAG>_gaff2.prepin           GAFF2-typed residue template
  <TAG>_gaff2.frcmod
  <TAG>_amber.frcmod
  <TAG>.sdf                    capped Ace–ncAA–NMe definition
  <TAG>.pdb
  <TAG>_atom_mapping.csv
  <TAG>_amber.mc               prepgen mainchain file
  <TAG>_cap_indices.txt
  <TAG>_cap.qin
  <TAG>_rosetta_instructions.txt
  <TAG>_combined.weights
  conformer_summary.csv
  qm/                          optimized conformers + ESP cache
  validation.json              atom/chi/charge/PyRosetta checks
  manifest.json                settings, versions, SHA-256
  README.md                    per-residue notes
```

## Rosetta

```text
-extra_res_fa params/ncaa/<TAG>/<TAG>.params
```

The params carries `ALPHA_AA`/`L_AA` or `D_AA`, the backbone `POLY_*` map, and
CHI definitions. It uses the same atom names as the AMBER template, so Rosetta
PDBs can be fed to LEaP without renaming.

## Amber

```text
loadAmberPrep   <TAG>_amber.prepin
loadAmberParams <TAG>_gaff2.frcmod
loadAmberParams <TAG>_amber.frcmod
```

The `<TAG>_amber.prepin` is ff14SB-typed. The `<TAG>_gaff2.prepin` uses
lowercase GAFF2 atom types and is intended for GAFF2-only systems; do not mix
it with the ff14SB-typed frcmods in LEaP.

## What the template describes

The prepin/params is an **internal** alpha-amino-acid residue: N–H, CA, C=O,
HA, and sidechain. The Ace/NMe caps used during RESP are not part of the
template; their charges were frozen only to shape the fit.

## Reuse rules

Appropriate for an internal residue in a linear or head-to-tail cyclic peptide
under ff14SB, at the same chirality and protonation/tautomer state.

Not directly reusable for:

- terminal residues (keep an ACE/NME cap or parameterize a terminal variant)
- sidechain-modified residues (bridge, lactam, disulfide, stapling)
- N-methylated/peptoid/beta-amino-acid/depsipeptide backbones
- a different protonation or His tautomer
- a different force field without revalidation

Validate in the target peptide with `tleap` `check` and a short
minimization/MD before production. See
[`docs/ncaa-parameterization.md`](../../docs/ncaa-parameterization.md).
