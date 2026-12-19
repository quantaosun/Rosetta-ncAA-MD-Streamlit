# ncAA parameterization scripts

Residue-agnostic orchestration of the Wijesiri & Brown (2025) ncAA workflow,
with macOS-compatible QM and conformer engines. See
[`docs/ncaa-parameterization.md`](../../docs/ncaa-parameterization.md) for the
method, validation, and reuse rules.

## Quick start

```bash
conda activate rosetta

python scripts/ncaa/ncaa_pipeline.py \
  --name 3YM \
  --input /path/to/3YM-Fmoc.smiles \
  --protecting-groups fmoc \
  --parent-aa TYR \
  --n-confs 10 --n-resp 5 --jobs 2 --threads 2
```

Input is a **free or protected** alpha-amino acid (path or SMILES string), not
the capped `Ace–ncAA–NMe` output. Output is published to
`params/ncaa/<NAME>/` and a working copy is kept in `~/ncaa_work/<NAME>/`.

Run one stage at a time with `--stage prototype|minimize|conformers|qm|resp|
validate|publish|doctor`. Stages cache; `--force` reruns.

## Deployment

| Target | Command / notebook |
|---|---|
| Ubuntu / Linux | `bash scripts/ncaa/install_ubuntu.sh` |
| Ubuntu one-liner | `curl -fsSL https://raw.githubusercontent.com/quantaosun/Rosetta-ncAA-MD-Streamlit/main/scripts/ncaa/install_ubuntu.sh \| bash` |
| Google Colab | `notebooks/ncaa_parameterization_colab.ipynb` |
| Binder | `binder/` + `notebooks/ncaa_binder_demo.ipynb` |

`install_ubuntu.sh` bootstraps Miniforge if needed, creates the `rosetta` and
`ncaa-qm` envs from `environments/*-linux.yml`, clones the paper repo,
applies the patch, and writes `$NCAA_ROOT/ncaa_env.sh`. Re-running it is safe.
A licensed Rosetta source tree is required only for the `prototype` stage:
pass `ROSETTA_SRC=/path/to/source`.

## JupyterLab

```bash
conda activate rosetta
jupyter lab
# open notebooks/ncaa_parameterization.ipynb, kernel "Python 3 (rosetta)"
```

## Files

| File | Purpose |
|---|---|
| `ncaa_pipeline.py` | Residue-agnostic driver and importable `Config`/`Pipeline` API |
| `1_generate_ncaa_conformers_rdkit.py` | RDKit replacement for BCL conformer generation |
| `psi4_opt.py` | Psi4 HF/3-21G geometry optimization (HF-3C electronic level) |
| `psi4_esp.py` | Psi4 HF/6-31G(d) ESP on a GAMESS-compatible 4-layer Connolly grid; emits GAMESS-style `.dat` |
| `run_ncaa_qm_conformer.sh` | Manual one-conformer opt+ESP wrapper |
| `split_sdf_xyz.py` | Multi-conformer SDF → one XYZ per conformer |
| `rename_rosetta_params_atoms.py` | Automatic greek-key → PDB/AMBER name mapping |
| `sync_params_charges.py` | Copy RESP charges from the prepin into the Rosetta `.params` (shared electrostatics) |
| `fastbin/pyresp_gen.py` | Fast drop-in stage writer for `5_resp.sh` (seconds, not minutes) |
| `fastbin/py_resp.py` | Drop-in `py_resp.py` front-end: fixes the paper's Å/Bohr ESP units and flat stage-1 qin format |
| `install_ubuntu.sh` | One-shot Linux/Miniforge installer |
| `patches/ncaa_workflow-macos.patch` | Portability patches for the paper repo |

## Environments

- `rosetta`: AmberTools, PyRESP, PyRosetta, RDKit, Open Babel, JupyterLab
- `ncaa-qm`: Psi4, RDKit, NumPy

The driver calls `conda run -n ncaa-qm python` for Psi4. Override with
`--qm-python` or `NCAA_QM_PYTHON`.

## Paper checkout

`ncaa_pipeline.py` needs the paper's repository. The portability patch was
tested against `ncaa_workflow` commit `d9c84e4`.

```bash
export NCAA_WORKFLOW=/path/to/ncaa_workflow
export ROSETTA_SRC=/path/to/rosetta/source
```

If the checkout is unpatched, apply:

```bash
cd "$NCAA_WORKFLOW"
git apply /path/to/Rosetta-ncAA-MD-Streamlit/scripts/ncaa/patches/ncaa_workflow-macos.patch
```
