#!/usr/bin/env bash
# Staged manual install for the local Rosetta / PyRosetta environment.
#
# Run ONE stage at a time, check the output, then decide the next:
#
#   ./scripts/install-manual.sh a       # core: PyRosetta 2026.47 + JupyterLab + RDKit
#   ./scripts/install-manual.sh verify  # smoke test what exists so far
#   ./scripts/install-manual.sh b       # GAFF / energetics (ambertools, openmm, ...)
#   ./scripts/install-manual.sh c       # PyMOL
#   ./scripts/install-manual.sh d       # rosetta CLI binaries (OPTIONAL, may clash)
#   ./scripts/install-manual.sh f       # Jupyter kernel + launcher
#   ./scripts/install-manual.sh export  # write environments/environment.yml
#
# Nothing here runs automatically beyond the stage you name.

set -euo pipefail

MAMBA=/opt/homebrew/Caskroom/miniforge/base/bin/mamba
PREFIX=/opt/homebrew/Caskroom/miniforge/base/envs/rosetta
ENV=rosetta
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RC=https://conda.rosettacommons.org
PYROSETTA_PIN="pyrosetta=2026.47+release.d19ea13282=py312_0"
ROSETTA_PIN="rosetta=2026.47+release.d19ea13282=0"

need_arm64() {
  python3 - <<'EOF'
import platform, sys
assert platform.machine() == "arm64", "ERROR: not arm64 — do not proceed"
print("arch ok:", platform.machine(), sys.version.split()[0])
EOF
}

stage_a() {
  need_arm64
  echo ">>> Stage A: creating env '$ENV' (≈1.4 GB download)"
  "$MAMBA" create -n "$ENV" \
    -c "$RC" -c conda-forge \
    python=3.12 "$PYROSETTA_PIN" \
    jupyterlab ipykernel ipywidgets rdkit openbabel py3dmol -y
}

stage_b() {
  echo ">>> Stage B: GAFF / energetics (≈1.5 GB)"
  "$MAMBA" install -n "$ENV" -c conda-forge \
    ambertools openmm parmed openff-toolkit -y
}

stage_c() {
  echo ">>> Stage C: PyMOL"
  "$MAMBA" install -n "$ENV" -c conda-forge "pymol-open-source=3.1" -y
}

stage_d() {
  echo ">>> Stage D: rosetta CLI binaries (optional; ≈1.8 GB)"
  "$MAMBA" install -n "$ENV" -c "$RC" -c conda-forge "$ROSETTA_PIN" -y
}

stage_f() {
  echo ">>> Stage F: register Jupyter kernel + launcher"
  "$PREFIX/bin/python" -m ipykernel install --user --name "$ENV" \
      --display-name "Rosetta (py312)"
  mkdir -p "$HOME/rosetta/notebooks"
  cat > "$HOME/rosetta/launch.sh" <<'LAUNCH'
#!/usr/bin/env bash
exec /opt/homebrew/Caskroom/miniforge/base/envs/rosetta/bin/jupyter lab \
     --notebook-dir="$HOME/rosetta/notebooks" "$@"
LAUNCH
  chmod +x "$HOME/rosetta/launch.sh"
  echo "launcher: ~/rosetta/launch.sh"
}

stage_verify() {
  echo ">>> Verification"
  "$PREFIX/bin/python" - <<'EOF'
import importlib, sys
checks = [
    ("pyrosetta", "pyrosetta"),
    ("rdkit", "rdkit"),
    ("openbabel", "openbabel"),
    ("numpy", "numpy"),
]
for label, mod in checks:
    try:
        importlib.import_module(mod)
        print(f"  OK   {label}")
    except Exception as e:
        print(f"  FAIL {label}: {e}")

try:
    import pyrosetta
    pyrosetta.init("-mute all")
    from pyrosetta import pose_from_sequence
    p = pose_from_sequence("ACDEFGHIKLMNPQRSTVWY")
    print("  OK   pose_from_sequence, size =", p.size())
    import pyrosetta.rosetta.protocols.cyclic_peptide as cp
    print("  OK   cyclic_peptide API,", len([x for x in dir(cp) if not x.startswith('_')]), "symbols")
except Exception as e:
    print("  FAIL pyrosetta:", e)

for mod in ("ambertools_missing_check_placeholder",):
    pass
for label, mod in (("openmm", "openmm"), ("parmed", "parmed"), ("openff", "openff.toolkit")):
    try:
        importlib.import_module(mod)
        print(f"  OK   {label}")
    except Exception as e:
        print(f"  --   {label} not installed yet ({type(e).__name__})")
EOF
  echo "--- external commands on PATH ---"
  for cmd in antechamber parmchk2 sqm tleap pymol; do
    if [ -x "$PREFIX/bin/$cmd" ]; then echo "  OK   $cmd"; else echo "  --   $cmd not installed"; fi
  done
}

stage_export() {
  mkdir -p "$REPO/environments"
  "$MAMBA" env export -n "$ENV" --no-builds > "$REPO/environments/environment.yml"
  echo "wrote $REPO/environments/environment.yml"
  "$PREFIX/bin/python" -c "import pyrosetta; print('pyrosetta:', pyrosetta.version())" || true
}

case "${1:-}" in
  a|A) stage_a ;;
  b|B) stage_b ;;
  c|C) stage_c ;;
  d|D) stage_d ;;
  f|F) stage_f ;;
  verify) stage_verify ;;
  export) stage_export ;;
  *) sed -n '2,20p' "$0" ;;
esac
