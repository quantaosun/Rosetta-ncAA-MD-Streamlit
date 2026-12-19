#!/usr/bin/env bash
# Terminal 1 helper: start the local PyRosetta/Psi4/AmberTools compute worker
# for Split Mode (Streamlit Cloud UI <-> Mac/Ubuntu local compute).
#
# Usage:
#   bash cloud_local_split/01_start_worker.sh [PORT]
# Optional env vars:
#   NCAA_WORKER_TOKEN="my-fixed-secret"  (auto-generated if unset)

set -euo pipefail

PORT="${1:-8765}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Prefer the active Python if it has PyRosetta; otherwise auto-locate the rosetta conda env.
PY_BIN=""
if command -v python >/dev/null 2>&1 && python -c "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('pyrosetta') else 1)" 2>/dev/null; then
    PY_BIN="$(command -v python)"
else
    for cand in \
        "/opt/homebrew/Caskroom/miniforge/base/envs/rosetta/bin/python" \
        "/opt/homebrew/Caskroom/miniconda/base/envs/rosetta/bin/python" \
        "${HOME}/miniforge3/envs/rosetta/bin/python" \
        "${HOME}/miniconda3/envs/rosetta/bin/python" \
        "${HOME}/anaconda3/envs/rosetta/bin/python" \
        "/opt/conda/envs/rosetta/bin/python"
    do
        if [[ -x "${cand}" ]]; then
            PY_BIN="${cand}"
            break
        fi
    done
fi

if [[ -z "${PY_BIN}" ]]; then
    echo "ERROR: Could not find a Python interpreter with PyRosetta." >&2
    echo "Activate your rosetta conda environment first:  conda activate rosetta" >&2
    exit 1
fi

echo "Starting Rosetta-ncAA-MD-Streamlit compute worker using: ${PY_BIN}"
cd "${REPO_ROOT}"
exec "${PY_BIN}" scripts/ncaa/compute_server.py --port "${PORT}"
