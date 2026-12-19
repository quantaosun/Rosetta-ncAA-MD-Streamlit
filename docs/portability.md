# Portability — running this on another machine

This document provides a **reproducible recipe** for building the local Rosetta /
PyRosetta + AmberTools + OpenMM + Psi4 stack on macOS (Apple Silicon) and Ubuntu Linux
via `scripts/setup.sh` and `scripts/ncaa/install_ubuntu.sh`.

---

## Prerequisites on any target machine

| | |
|---|---|
| conda | miniforge or miniconda, on `PATH`. `setup.sh` discovers the base via `conda info --base`; nothing is hardcoded. |
| disk | ≥ 12 GB free (installed ≈ 10.4 GB + a package cache that can reach 18 GB) |
| network | reachable `conda.rosettacommons.org` (slow: ~15 KB/s **per connection** — expect ~25 h for the 1.4 GB PyRosetta package if it goes slowly) |
| git | for the read-only source tree (Stage E) |

Optional: an NVIDIA GPU is **not** used. Nothing here needs CUDA.

---

## Supported platforms

| Platform | Status | Notes |
|---|---|---|
| `osx-arm64` (Apple Silicon) | ✅ verified 2026-11-29 | this machine |
| `linux-64` | documented, not yet exercised | expect the same package set; dylib hook not needed |
| `linux-aarch64` | documented, not yet exercised | verify `pyrosetta` builds exist for the pinned version |

`setup.sh` refuses any other combination rather than half-installing.

Before installing on a new platform, confirm the pinned version has a build
there:

```bash
conda search -c https://conda.rosettacommons.org \
    --platform linux-64 "pyrosetta=2026.47"
conda search -c https://conda.rosettacommons.org \
    --platform linux-64 "rosetta=2026.47"
```

The pin exists because `2026.48` ships only a `py310` osx-arm64 build and **no**
`rosetta` CLI package at all. `2026.47+release.d19ea13282` is the newest version
where both packages exist for every Python from 3.9 to 3.14.

---

## Three ways to install

### 1. Online (default, most portable)

```bash
bash scripts/setup.sh --dry-run     # inspect the plan
bash scripts/setup.sh               # interactive
bash scripts/setup.sh --yes         # unattended
```

conda resolves, downloads and **verifies each package against the channel's
sha256**. Nothing is side-loaded, so nothing can be silently corrupted.

### 2. Side-load a downloaded package (fast path, when the channel is slow)

The channel throttles per connection. A parallel fetch (16 streams) reached
~250 KB/s versus ~15 KB/s for a single stream. If you do that, you must verify
the result — an independently assembled archive is otherwise unverifiable:

```bash
shasum -a 256 pyrosetta-2026.47+release.d19ea13282-py312_0.conda
# must equal the row in checksums.tsv; a mismatch means the assembler is broken

bash scripts/setup.sh --yes --local-pkg /path/to/pyrosetta-2026.47+release.d19ea13282-py312_0.conda
```

`setup.sh` re-checks the hash itself and refuses anything not listed in
`checksums.tsv` (override with `--force`, deliberately awkward).

To add a row after downloading on a new platform:

```bash
shasum -a 256 <file>                       # macOS
sha256sum  <file>                          # Linux
printf '%s\t%s\t%s\t%s\n' <platform> <filename> <size> <sha256> >> checksums.tsv
```

### 3. Selective install

```bash
bash scripts/setup.sh --yes --no-cli       # Python stack only (~6.8 GB)
bash scripts/setup.sh --yes --no-gaff      # skip AmberTools/OpenMM/OpenFF
bash scripts/setup.sh --yes --no-source    # skip the source tree
```

---

## What is OS-specific, and why

Only three things change between macOS and Linux. Everything else is conda.

### 1. libmamba cannot extract the PyRosetta archive on macOS

On macOS arm64, libmamba 2.x failed on a package whose sha256 matched the
channel:

```
critical libmamba Error reading from archive: Truncated ZIP file data
```

The archive was verified sound with `shasum`, Python `zipfile`, `/usr/bin/tar`
(libarchive) and `unzip -t`. conda's Python extractor installed it without
complaint.

→ `setup.sh` uses **conda** everywhere and never mamba. If you use mamba
yourself on Linux and hit the same error, the workaround is:

```bash
conda create -n rosetta -c conda-forge python=3.12 jupyterlab ipykernel \
    ipywidgets rdkit openbabel py3dmol -y
conda install -n rosetta /path/to/pyrosetta-*.conda -y   # names and files cannot mix
```

### 2. The C++ binaries record the builder's absolute dylib path

macOS binaries from the `rosetta` conda package embed:

```
/Volumes/scratch/w/rosetta/commits/rosetta/source/build/.../libdevel.dylib
```

The libraries ship beside the binaries in `$PREFIX/bin`, so the loader needs
`DYLD_LIBRARY_PATH=$PREFIX/bin`. `setup.sh` writes an **activation hook**
(`etc/conda/activate.d/`) rather than patching binaries with
`install_name_tool`, so a reinstall cannot leave a half-patched tree.

Identical hook for `LD_LIBRARY_PATH` on Linux is written too, harmless if the
Linux binaries carry correct `RUNPATH`.

Recreate it after any env rebuild:

```bash
bash scripts/patch-rosetta-cli.sh
```

### 3. Two environments, on both platforms

`rosetta` and `pyrosetta` both ship a `database/` tree at the same relative
paths. In one prefix, conda has two owners for those files: either it refuses,
or it clobbers and one package silently breaks. Two prefixes:

| Env | Contains | Use with |
|---|---|---|
| `rosetta` | PyRosetta, JupyterLab, RDKit, OpenBabel, PyMOL, AmberTools, OpenMM, ParmEd, OpenFF | notebooks, python |
| `rosetta-cli` | 32 compiled applications + `database/` | `rosetta_scripts`, `score_jd2`, … |

Both are built from the same commit, so a protocol behaves identically on each
side. The only thing that crosses is a **params file** — nothing is shared at
runtime.

---

## macOS-only issue: keep it out of Dropbox

`~/Desktop` is often a symlink into Dropbox. Environments under
`~/Library/CloudStorage/...` are a bad idea (sync churn, file-provider stalls,
permission weirdness).

`setup.sh` puts everything in `$HOME/rosetta` and the conda base's own `envs/`.
Neither is inside Dropbox. If your home directory itself syncs, pass a different
`WORK`.

---

## Verifying a fresh install

```bash
conda activate rosetta
python - <<'PY'
import pyrosetta; pyrosetta.init("-mute all")
from pyrosetta import pose_from_sequence
print(pyrosetta.version(), pose_from_sequence("ACDEFGHIKLMNPQRSTVWY").size())
import pyrosetta.rosetta.protocols.cyclic_peptide as cp
print("cyclic_peptide:", len([x for x in dir(cp) if not x.startswith('_')]))
PY
```

Expected: `2026.47+release…`, pose size `20`, `cyclic_peptide` in the 40s.

CLI side:

```bash
conda activate rosetta-cli
rosetta_scripts -help | head -3
score_jd2 -database "$CONDA_PREFIX/database" -in:file:s test.pdb -out:nooutput
```

---

## Repair and removal

| Symptom | Fix |
|---|---|
| `Library not loaded: /Volumes/scratch/…` | `bash scripts/patch-rosetta-cli.sh` |
| `Truncated ZIP file data` on a hash-good package | use `conda`, not `mamba`; see above |
| Kernel missing in JupyterLab | `"$PREFIX/bin/python" -m ipykernel install --user --name rosetta --display-name "Rosetta (py312)"` |
| Start over | `conda env remove -n rosetta -y && conda env remove -n rosetta-cli -y` |
| Reclaim cache | `mamba clean --all -y` or `conda clean --all -y` |
