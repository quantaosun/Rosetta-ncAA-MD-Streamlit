# Non-canonical amino acid (ncAA) parameterization

This repository implements the workflow of:

> Wijesiri, R. D. & Brown, B. P. **Parameterizing Non-Canonical Amino Acids
> for Cyclic Peptide Simulations.** *Methods in Enzymology* **2025**, 723,
> 167–194. doi:10.1016/bs.mie.2025.09.020.
> Code: <https://github.com/bpBrownLab/ncaa_workflow>

The method produces one shared molecular definition for Rosetta and
AMBER/AmberTools, so the two packages no longer disagree about atom names,
atom order, or connectivity:

- **Rosetta:** polymer `.params`, CHI records, `POLY_*` metadata
- **AMBER:** RESP charges, `.prepin`, `.frcmod`, typed `.mol2`

The central idea is a **capped dipeptide model**, `Ace–ncAA–NMe`. The caps
embed the residue in a peptide-like electrostatic environment while the RESP
charges are fitted. Cap charges are frozen, and the caps are removed from the
final residue template. On polymerization the residue uses its own N–H and C=O
to form the same amide bonds it had in the model. This is why a capped
calculation can be reused for an **internal** residue in a peptide — including
a head-to-tail cyclic peptide.

---

## 1. What is installed, and what macOS forced us to replace

| Component | Paper | This machine | Status |
|---|---|---|---|
| Prototype, MM minimization, ESP parsing, RESP | `ncaa_workflow` scripts | Same scripts, small portability patches | working |
| Conformer generation | BCL (`bcl-apps-static.exe`) | **RDKit ETKDGv3 + MMFF94s** | replacement |
| Geometry optimization | GAMESS HF-3C | **Psi4 HF/3-21G** | replacement |
| ESP | GAMESS HF/6-31G(d) | **Psi4 HF/6-31G(d)** | same level |
| RESP | PyRESP | PyRESP (AmberTools 26) | working |
| Rosetta params | `molfile_to_params_polymer.py` | Same, plus a name-mapping shim | working |

### Why these replacements are faithful

- **HF-3C is HF/3-21G + D3 dispersion + a gCP counterpoise correction.**
  The electronic-structure level of the paper's geometry optimization is
  therefore HF/3-21G. We optimize at that level and keep the paper's
  HF/6-31G(d) ESP. HF-3C itself is unavailable here because the `gcp` on
  `PATH` is GNU coreutils' `gcp`, not Grimme's counterpoise tool.
  **Caveat:** the paper's Boltzmann weights come from HF-3C energies; this
  pipeline uses HF/3-21G energies. The ensemble is therefore weighted slightly
  differently. For production, compute HF-3C single points on the same
  optimized geometries (GAMESS + GCP, or another HF-3C implementation) and
  re-run the RESP fit. The QM cache under `qm/` contains the geometries.
- **BCL is a Linux-only static binary.** RDKit's ETKDGv3 + MMFF94s reproduces
  the two jobs BCL did: initial 3D cleanup and a backbone-constrained conformer
  ensemble. The adapter constrains N, CA, C, and O and samples only the
  sidechain, matching the paper's design.
- **Psi4 writes GAMESS-style PUNCH `.dat` files** in the format
  `4_parse_esp_data.py` expects, so the paper's parser and Boltzmann weighting
  run unchanged. The ESP grid reproduces GAMESS's `$PDC PTSEL=CONNOLLY`
  defaults: four fused-sphere shells at 1.4, 1.6, 1.8 and 2.0 × vdW radii
  (`VDWSCL=1.4`, `VDWINC=0.2`, `LAYER=4`) at 1.0 points/Å² (`PTDENS=0.28`
  au⁻²). A single outer shell leaves buried C/N atoms undetermined and the
  RESP fit collapses their charges — see §6.

### Not installed (and not needed)

| Missing | Reason | Consequence |
|---|---|---|
| GAMESS | No macOS binary; academic source build | Psi4 replaces it |
| BCL | Linux-only binary | RDKit replaces it |
| Grimme `gcp` | Name collision with coreutils | HF-3C unavailable; HF/3-21G used |
| `pmemd` | GPU build absent | `sander` is available for validation |
| `pybel` | Deprecated in Open Babel 3 | `openbabel` module and `obabel` CLI work |
| xTB/CREST | xTB crashes in LAPACK on this Mac | Not used; RDKit generates conformers |

---

## 2. Environments

Two conda environments are used:

| Environment | Contains | Used for |
|---|---|---|
| `rosetta` | AmberTools 26, PyRESP, PyRosetta, RDKit, Open Babel, JupyterLab | prototype, MM, conformers, RESP, params, validation, notebook |
| `ncaa-qm` | Psi4 1.10.2, RDKit, NumPy | Psi4 optimization and ESP |

```bash
# macOS (exported snapshots)
conda env create -f environments/environment.yml      # rosetta
conda env create -f environments/ncaa-qm.yml           # Psi4

# Linux / Colab / Binder (clean, portable specs)
conda env create -f environments/rosetta-linux.yml
conda env create -f environments/ncaa-qm-linux.yml
```

The driver resolves the QM interpreter automatically: if Psi4 is importable in
the current process it uses that; otherwise it calls
`conda run -n ncaa-qm python`. Override with `--qm-python` or
`NCAA_QM_PYTHON`.

### Deployment targets

| Target | Entry point | What it is for |
|---|---|---|
| macOS | `notebooks/ncaa_parameterization.ipynb` | validated feasibility run; small ensembles |
| Ubuntu / Linux | `scripts/ncaa/install_ubuntu.sh` | recommended production path |
| Google Colab | `notebooks/ncaa_parameterization_colab.ipynb` | clean Linux runtime; can rerun QM/RESP from the published 3YM prototype and run a short Amber/OpenMM MD demo with the new prepin/frcmod |
| Binder / repo2docker | `binder/` + `notebooks/ncaa_binder_demo.ipynb` | inspect and reuse published parameters; not enough RAM/CPU for QM |

The Ubuntu one-liner (clones this repository if it is not already present):

```bash
curl -fsSL https://raw.githubusercontent.com/quantaosun/Rosetta-ncAA-MD-Streamlit/main/scripts/ncaa/install_ubuntu.sh | bash
```

With a licensed Rosetta source tree:

```bash
ROSETTA_SRC=$HOME/rosetta/source \
  curl -fsSL https://raw.githubusercontent.com/quantaosun/Rosetta-ncAA-MD-Streamlit/main/scripts/ncaa/install_ubuntu.sh | bash
```

It installs Miniforge if needed, creates the `rosetta` and `ncaa-qm` envs from
`environments/rosetta-linux.yml` and `environments/ncaa-qm-linux.yml`, clones
the paper repo at `d9c84e4`, applies the portability patch, writes
`$NCAA_ROOT/ncaa_env.sh`, and runs `--stage doctor`. Re-running is safe: it
does not delete existing envs or checkouts.

Binder is deliberately lean (`binder/environment.yml`): RDKit, Open Babel,
JupyterLab and the analysis stack. It cannot run the QM jobs. A larger
repo2docker deployment can replace that file with the two Linux env specs and
run `postBuild` as-is. `requirements.txt` is a pip-only, analysis-only
fallback; AmberTools and Psi4 are conda-only.

**GPU note.** Psi4 HF/3-21G and HF/6-31G(d) ESP are CPU calculations. A GPU
does not accelerate this workflow. Colab/Ubuntu help through a reproducible
Linux environment and more RAM/cores; use the GPU for other MD/QM engines.

---

## 3. Input conventions

**Give a free or protected alpha-amino acid.** The paper's example is
Fmoc-3YM:

```text
C(=O)([C@@H](N)Cc1cc(c(O)cc1)OC)O
```

- If the input carries a protecting group, pass `--protecting-groups fmoc`
  (or `boc`, `cbz`, …).
- If the input is a free amino acid, pass no protecting groups.
- The prototype adds acetyl (N) and N-methylamide (C) caps itself.
- **Do not feed back the capped `Ace–ncAA–NMe` SDF produced by the pipeline.**
  It already has caps; re-capping creates unreachable atoms and crashes
  Rosetta's greek-namer. Use `--remove-existing-caps` only for a structure
  that genuinely carries ACE/NME caps.
- Set chirality explicitly (`--chirality L|D`). The prototype's `detect` mode
  can label an S-CIP residue as `D_AA`; the paper's own example uses
  `--chirality-mode assign --target-chirality L`.

Example (3YM; the paper ships this input at
`code/examples/inputs/3YM-Fmoc.smiles` inside its checkout):

```bash
conda activate rosetta
python scripts/ncaa/ncaa_pipeline.py run \
  --name 3YM \
  --input /path/to/3YM-Fmoc.smiles \
  --protecting-groups fmoc --parent-aa TYR \
  --n-confs 10 --n-resp 5 --jobs 2 --threads 2
```

On a machine without the paper checkout, set `NCAA_WORKFLOW` to the
`ncaa_workflow` clone and `ROSETTA_SRC` to the Rosetta source directory.

---

## 4. Stages

| Stage | What happens | Main outputs |
|---|---|---|
| `prototype` | Remove protecting groups, add Ace/NMe caps, assign names/order, write `M  POLY_*`, generate Rosetta params | `<TAG>.sdf`, `<TAG>_0001.pdb`, `<TAG>.params`, `<TAG>_atom_mapping.csv`, cap files |
| `minimize` | Paper's two-stage MMFF94s minimization (restrained, then free) | `<TAG>.cst_min.sdf`, `<TAG>.min.sdf` |
| `conformers` | RDKit ETKDGv3 + MMFF94s with N/CA/C/O constrained; cluster | `<TAG>.confs.sdf` |
| `qm` | Split to XYZ; Psi4 HF/3-21G optimization; HF/6-31G(d) ESP | `qm/confs/conf*.opt.xyz`, `*.opt.esp.dat` |
| `resp` | Paper's `5_resp.sh`: Boltzmann weights, frozen caps, two-stage RESP; fast drop-in stage writer and unit/format shim by default; RESP charges then copied into the `.params` | `<TAG>_amber.prepin`, `<TAG>_gaff2.prepin`, `*.frcmod`, typed `.mol2`, updated `<TAG>.params` |
| `validate` | Atom/chi counts, residue net charge, PyRosetta load | `validation.json` |
| `publish` | Copy reusable artifacts + small QM cache + manifest | `params/ncaa/<TAG>/` |

Each stage is idempotent and skips existing outputs. `--force` reruns.

The RESP stage prepends `scripts/ncaa/fastbin/` to `PATH`, so `5_resp.sh`
finds the fast stage writer instead of AmberTools' `pyresp_gen.py`. The
writer emits only the structural fields that `5_resp.sh` keeps (`nmol`,
`natoms`, element order); `5_resp.sh` then applies the cap constraints and
inter-conformer equivalencing itself. Pass `--paper-pyresp` to use AmberTools'
generator; the `py_resp.py` shim below still runs in that mode, because both
its fixes are needed with either generator.

The same `PATH` entry supplies `fastbin/py_resp.py`, a transparent front-end
for AmberTools' `py_resp.py`. It repairs two mismatches between the paper's
scripts and `py_resp.py` itself: the paper writes ESP coordinates in Å while
`py_resp.py` treats every coordinate as Bohr (scaling all charges by 0.529),
and the stage-1 qin file is written as flat `atm elem ivary q` rows while
`py_resp.py` expects its own `%FLAG` restart format (misassigning the cap
charges). Set `NCAA_ESP_UNITS=bohr` if you feed an ESP file that is already in
Bohr.

After the prepin exists, `sync_params_charges.py` copies its charges into the
Rosetta `.params` by atom name (three decimals, original column layout
preserved). The paper leaves the parent-rotamer charges in the params, so
Rosetta and AMBER would otherwise score the same residue with different
electrostatics. Disable with `--no-sync-params-charges` to reproduce the
paper's files exactly.

### Atom-name reconciliation (the Rosetta/AMBER seam)

Rosetta's `molfile_to_params_polymer.py` assigns greek-key names
(`OZ1`, `OT2`, `CT1`, …) that do not match the PDB/AMBER names used by the
prototype and LEaP. `scripts/ncaa/rename_rosetta_params_atoms.py` derives the
mapping automatically:

1. Read `<TAG>_0001.pdb` (params order, coordinates).
2. Read `<TAG>.sdf` (`<PDBAtomNames>` property, coordinates).
3. Match each params atom to the nearest SDF atom.
4. Apply the same `fix_amber_name` rule as `5_resp.sh` (leading digits move to
   the end: `1HB → HB1`, `1H2 → H21`).
5. Rename only name-bearing fields; never Rosetta/MM type columns.

On 3YM the match is exact (worst distance 0.0007 Å) and reproduces the
validated names:

```text
N CA C O CB CG CD1 CD2 CE1 CE2 OG1 CZ C2 OG HA H
HB1 HB2 HD1 HD2 HE2 H21 H22 H23 HG
```

Manual overrides are still possible with `--map OLD=NEW`.

---

## 5. Published artifacts

```
params/ncaa/<TAG>/
  <TAG>.params                 Rosetta polymer params (PDB/AMBER names)
  <TAG>_amber.prepin           ff14SB-typed residue template
  <TAG>_gaff2.prepin           GAFF2-typed residue template
  <TAG>_gaff2.frcmod
  <TAG>_amber.frcmod
  <TAG>.sdf                    capped dipeptide definition
  <TAG>.pdb                    prototype PDB
  <TAG>_atom_mapping.csv
  <TAG>_amber.mc               prepgen mainchain file
  <TAG>_cap_indices.txt
  <TAG>_cap.qin
  <TAG>_rosetta_instructions.txt
  <TAG>_combined.weights
  conformer_summary.csv
  qm/                          optimized XYZ, energies, ESP .dat
  validation.json              atom/chi/charge/PyRosetta checks
  manifest.json                settings, versions, SHA-256
  README.md                    per-residue usage notes
```

Rosetta:

```text
-extra_res_fa params/ncaa/3YM/3YM.params
```

Amber:

```text
loadAmberPrep 3YM_amber.prepin
loadAmberParams 3YM_gaff2.frcmod
loadAmberParams 3YM_amber.frcmod
```

Use `<TAG>_amber.prepin` with the ff14SB-typed frcmods. The
`<TAG>_gaff2.prepin` uses lowercase GAFF2 atom types and is **not** directly
loadable with ff14SB in LEaP; it is there for GAFF2-only systems. This mirrors
the paper's GAFF2-first / ff14SB-override typing scheme.

---

## 6. Validation performed

- **Prototype / naming:** 3YM produces 37 atoms (25 residue + 12 cap), 25 params
  atoms, 4 CHI records, `ALPHA_AA L_AA`, and exact graph equality between the
  params and the prepin mol2.
- **Rosetta:** the params loads as a polymer alpha-AA residue; parent TYR
  rotamer packing works on an ALA–3YM–ALA chain.
- **Amber:** LEaP `loadAmberPrep` + both frcmods on `ACE–GLY–3YM–GLY–NME`
  gives zero errors and zero warnings; an explicit N→C cyclization of the same
  sequence gives `Unit is OK`. Residue net charge is 0.000000 (prepin charge
  sum −1 × 10⁻⁶).
- **Shared charges:** after `sync_params_charges.py`, the 25 `.params` charge
  values match the prepin to ≤0.0005 e (three-decimal rounding) and still sum
  to 0.000. PyRosetta loads the synced params (25 atoms, 4 χ).
- **RESP:** the 5-conformer ensemble completes with cap charges frozen,
  Boltzmann weights 0.18–0.27, and a residue net charge of 0.000000. The
  final prepin charges are chemically sensible and close to ff14SB in
  magnitude, e.g. backbone C 0.410, O −0.448, N −0.267, amide H 0.208,
  HA 0.096; phenol OG −0.384 / HG 0.297. The true weighted ESP fit residual
  (recomputed from the charges on the multi-shell grid) is 0.14 for stage 1
  and 0.17 for stage 2. **Do not read the `RRMSE` printed by
  `py_resp.py`** — see below.
- **RESP cost:** the paper's `5_resp.sh` calls AmberTools' `pyresp_gen.py`,
  whose O(N²) symmetry analysis is discarded later by `5_resp.sh` itself.
  On 5 conformers it ran >20 min per stage. `scripts/ncaa/fastbin/pyresp_gen.py`
  writes the same structural stage files in 0.3 s; the complete 5-conformer
  RESP fit then takes ~10–15 s. Use `--paper-pyresp` to run AmberTools'
  generator.
- **QM cost:** one conformer at HF/3-21G + HF/6-31G(d) takes ~7–10 min at 2
  threads on this Mac. The 5-conformer ensemble took ~18 min wall at 2 jobs;
  a 10-conformer ensemble is ~40–60 min.
- **Generality:** a second, unrelated residue (ABZ, free
  L-2-aminobutyric acid, no protecting group, no parent rotamers) completed the
  prototype, MM-minimization, and 3-conformer stages without changes to the
  code, confirming the driver is not 3YM-specific.

### Three fixed RESP bugs, and how to read `py_resp.py` output

The first 3YM run of this port produced charges 5–10× too small. Three
independent defects were responsible; all are fixed in the scripts shipped
here:

1. **Single ESP shell instead of GAMESS's four.** A grid at only
   `vdW + 1.4 Å` leaves buried C/N atoms poorly constrained, so the RESP
   restraint collapses their charges. `psi4_esp.py` now builds the GAMESS
   `CONNOLLY` grid (4 shells, 1.4–2.0 × vdW, 1.0 Å⁻²).
2. **Å vs Bohr.** `4_parse_esp_data.py` writes ESP coordinates in Å, but
   `py_resp.py` reads both atom and grid coordinates as Bohr, scaling every
   charge by 0.529. `fastbin/py_resp.py` converts the ESP file before
   handing it to the real `py_resp.py`.
3. **Flat stage-1 qin.** `5_resp.sh` writes `atm elem ivary charge` rows,
   but `py_resp.py` expects `%FLAG` restart files and skips `natm + 9` lines
   per molecule, landing cap charges on the wrong atoms. The same front-end
   rewrites the flat file into the expected format.

Don't panic at a printed `RRMSE ≈ 0.7–0.9`. `py_resp.py` computes each
molecule's residual **unweighted** but divides by `ssvpot_list`, which it
accumulated **weighted by wt²**. For Boltzmann weights ≈0.18 that inflates the
number ~5×. It also evaluates all molecules with the last molecule's
`mat_pot` rows. The numbers above are the true values, recomputed directly
from the charges and the ESP data; a small script to reproduce them is
straightforward (`Σ(Σq/r − V)² / ΣV²` per conformer, weighted by the
Boltzmann probability squared).

The restraint is genuinely strong: with `qwt = 0` in stage 1 the nearly
singular ESP normal matrix makes the fit diverge, so the restrained solution
is the physical one. Passing `sqrt(probability)` instead of the probability
would restore classical single-conformer data weight (PyRESP squares the
weight internally); in control runs that gave larger, more ff14SB-like
stage-1 charges (backbone C ≈0.58, O ≈−0.57, N ≈−0.37) but the stage-2 fit
became unstable, so the driver keeps the paper's probability convention.

---

## 7. Reusing a capped parameterization in a cyclic peptide

**Short answer: yes for an internal alpha-amino-acid residue, including
head-to-tail cyclic peptides, under ff14SB. Not literally for “any peptide.”**

Why it works:

- The caps are surrogates for the neighboring peptide bonds. Their charges are
  frozen, so the ncAA's own charges are fitted in a peptide-like field.
- On polymerization the caps are removed and the residue forms the same amide
  bonds through its N–H and C=O. A head-to-tail cyclic peptide is the best
  case: every residue is internal, and ring closure is just another amide bond.
- The backbone-constrained conformer ensemble was designed to improve
  transferability across phi/psi.

Where it does **not** transfer directly:

| Situation | Why | What to do |
|---|---|---|
| Linear N- or C-terminal residue | The template is an internal residue; terminal charges differ | Keep an ACE/NME cap at that terminus, or parameterize a terminal variant |
| Sidechain bridge / lactam / disulfide / stapling | The linked sidechain atoms are different chemistry | Parameterize the modified residue |
| N-methylated, peptoid, beta-amino acid, depsipeptide | Outside the paper's alpha/N–H scope | Different workflow |
| Different protonation or His tautomer | RESP charges depend on the state | Parameterize that state |
| D vs L | Chirality is fixed in the template | Separate parameterization |
| Charged/aromatic neighbors, salt bridges, unusual cyclization phi/psi | RESP transferability is not perfect | Run LEaP `check` + short minimization/MD; compare backbone charge drift |

The paper's own scope limits apply: ff14SB, alpha-amino acids only, and no
custom rotamer library for exotic residues. Parent rotamers (e.g. TYR for 3YM)
are an approximation and should be checked for very different sidechains.

---

## 8. macOS portability patches

The paper scripts are used from a separate `ncaa_workflow` checkout. The local
patches are recorded in `scripts/ncaa/patches/ncaa_workflow-macos.patch` and
were tested against `ncaa_workflow` commit `d9c84e4`:

- `5_resp.sh`:
  - portable `case` parser instead of GNU `getopt`
  - temp-file `mv` instead of `sed -i`
  - guarded cluster-specific Amber source
  - `prepgen` run from its output directory with basenames (avoids SIGTRAP on
    long absolute paths)
- `ncaa_generate_prototype.py`:
  - RDKit 2026 compatibility
  - ETKDG coordinate map constrains only N/CA/C/O (constraining H can fail
    with “Could not triangle bounds smooth molecule”)

Apply with:

```bash
cd /path/to/ncaa_workflow
git apply /path/to/Rosetta-ncAA-MD-Streamlit/scripts/ncaa/patches/ncaa_workflow-macos.patch
```

On Ubuntu, GAMESS and BCL can be installed natively; the driver can then use
them, but the Psi4/RDKit path is fully supported and is what this repository
tests.

---

## 9. Reproducibility

`params/ncaa/<TAG>/manifest.json` records:

- the paper citation and repository
- input, protecting groups, chirality, charge, parent rotamer
- conformer/RESP counts and QM basis sets
- Python, RDKit, NumPy, Psi4 versions
- SHA-256 hashes of every published file

The QM cache (`qm/`) contains the optimized geometries and ESP data needed to
re-fit charges or audit an entry without recomputing QM.
