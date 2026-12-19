# Binder / repo2docker

This directory makes the repository launchable on a Binder-style
repo2docker server:

- `environment.yml` — lean conda environment (RDKit, Open Babel, JupyterLab,
  NumPy/pandas/SciPy/Matplotlib, py3Dmol)
- `apt.txt` — small system dependencies
- `postBuild` — clones the paper's `ncaa_workflow` checkout, checks out the
  tested commit, and applies the portability patch

## What works on Binder

Open `notebooks/ncaa_binder_demo.ipynb`. It:

- reads `params/ncaa/3YM/manifest.json` and `validation.json`;
- displays the Rosetta params, the AMBER prepin charges, the RESP weights,
  and the QM conformer summary;
- draws the published capped dipeptide with RDKit;
- shows exactly how to load the result into Rosetta and LEaP.

This is the reusable-output path: inspect, compare, and copy the published
parameters without spending QM time.

## What does not work on Binder

Binder's default image has about 2 GB RAM and one CPU. It cannot build a full
AmberTools + Psi4 environment and cannot run the HF/6-31G(d) ESP jobs. The
`prototype` stage also needs a licensed Rosetta source tree, which is not
redistributable.

For the full workflow use one of:

| Target | How |
|---|---|
| Ubuntu workstation/server | `bash scripts/ncaa/install_ubuntu.sh` (see `docs/ncaa-parameterization.md`) |
| Google Colab | `notebooks/ncaa_parameterization_colab.ipynb` |
| Larger repo2docker deployment | replace `binder/environment.yml` with `environments/rosetta-linux.yml` plus `environments/ncaa-qm-linux.yml`, or create a second env in `postBuild`; provide `ROSETTA_SRC` at runtime |

## Building locally

```bash
jupyter-repo2docker .
```

or push the repo and use `https://mybinder.org/v2/gh/<owner>/<repo>/HEAD`.
