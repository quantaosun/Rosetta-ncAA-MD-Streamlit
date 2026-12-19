#!/usr/bin/env bash
# One-shot Ubuntu/Linux installer for the ncAA parameterization workflow.
#
# From inside a checkout:
#   bash scripts/ncaa/install_ubuntu.sh
#
# From anywhere (clones this repo into $NCAA_ROOT/Rosetta-ncAA-MD-Streamlit):
#   curl -fsSL https://raw.githubusercontent.com/quantaosun/Rosetta-ncAA-MD-Streamlit/main/scripts/ncaa/install_ubuntu.sh | bash
#
# With a licensed Rosetta source tree:
#   ROSETTA_SRC=$HOME/rosetta/source \
#     curl -fsSL .../install_ubuntu.sh | bash
#
# Environment overrides:
#   NCAA_ROOT          default: $HOME/rosetta/work/ncaa
#   ROSETTA_LOCAL_DIR  default: $NCAA_ROOT/Rosetta-ncAA-MD-Streamlit
#   NCAA_WORKFLOW_DIR  default: $NCAA_ROOT/ncaa_workflow
#   CONDA_ROOT         default: $HOME/miniforge3
#   ROSETTA_SRC        path to a Rosetta source tree (optional)
#   NCAA_WORKFLOW_COMMIT  default: d9c84e4 (tested paper commit)
#   NO_SHELL_RC=1      do not add the env file to ~/.bashrc
#   FORCE_ENV_UPDATE=1 update existing conda envs instead of skipping
#
# This script is deliberately non-destructive: it never deletes an existing
# conda env or checkout, and it only applies the portability patch when it is
# not already present.  Rosetta itself is licensed and is not downloaded.

set -euo pipefail

log()  { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '\nWARNING: %s\n' "$*" >&2; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

NCAA_ROOT="${NCAA_ROOT:-$HOME/rosetta/work/ncaa}"
ROSETTA_LOCAL_DIR="${ROSETTA_LOCAL_DIR:-$NCAA_ROOT/Rosetta-ncAA-MD-Streamlit}"
ROSETTA_LOCAL_REPO="${ROSETTA_LOCAL_REPO:-https://github.com/quantaosun/Rosetta-ncAA-MD-Streamlit.git}"
NCAA_WORKFLOW_DIR="${NCAA_WORKFLOW_DIR:-$NCAA_ROOT/ncaa_workflow}"
NCAA_WORKFLOW_REPO="${NCAA_WORKFLOW_REPO:-https://github.com/bpBrownLab/ncaa_workflow.git}"
NCAA_WORKFLOW_COMMIT="${NCAA_WORKFLOW_COMMIT:-d9c84e4}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"

mkdir -p "$NCAA_ROOT"

# ---------------------------------------------------------------------------
# 1. Locate or clone this repository
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
REPO_DIR=""
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/../../environments/rosetta-linux.yml" ]; then
  REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

if [ -z "$REPO_DIR" ]; then
  if [ -d "$ROSETTA_LOCAL_DIR/.git" ]; then
    log "Using existing checkout: $ROSETTA_LOCAL_DIR"
    REPO_DIR="$ROSETTA_LOCAL_DIR"
    git -C "$REPO_DIR" pull --ff-only || warn "git pull failed; continuing with existing checkout"
  else
    command -v git >/dev/null 2>&1 || die "git is required (apt-get install -y git)"
    log "Cloning $ROSETTA_LOCAL_REPO -> $ROSETTA_LOCAL_DIR"
    git clone "$ROSETTA_LOCAL_REPO" "$ROSETTA_LOCAL_DIR"
    REPO_DIR="$ROSETTA_LOCAL_DIR"
  fi
fi
[ -f "$REPO_DIR/environments/rosetta-linux.yml" ] \
  || die "not a Rosetta-ncAA-MD-Streamlit checkout: $REPO_DIR"

# ---------------------------------------------------------------------------
# 2. conda / mamba
# ---------------------------------------------------------------------------
if command -v conda >/dev/null 2>&1; then
  CONDA_EXE="$(command -v conda)"
elif [ -x "$CONDA_ROOT/bin/conda" ]; then
  CONDA_EXE="$CONDA_ROOT/bin/conda"
else
  command -v curl >/dev/null 2>&1 || die "curl is required to bootstrap Miniforge"
  case "$(uname -m)" in
    x86_64|amd64)  MF_ARCH="Linux-x86_64" ;;
    aarch64|arm64) MF_ARCH="Linux-aarch64" ;;
    *) die "unsupported architecture: $(uname -m)" ;;
  esac
  MF_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-${MF_ARCH}.sh"
  MF_TMP="$(mktemp -t miniforge.XXXXXX.sh)"
  log "No conda found; installing Miniforge to $CONDA_ROOT"
  curl -fsSL "$MF_URL" -o "$MF_TMP"
  bash "$MF_TMP" -b -p "$CONDA_ROOT"
  rm -f "$MF_TMP"
  CONDA_EXE="$CONDA_ROOT/bin/conda"
fi

# shellcheck disable=SC1091
source "$(dirname "$CONDA_EXE")/../etc/profile.d/conda.sh"
if command -v mamba >/dev/null 2>&1; then
  SOLVER=(mamba)
else
  SOLVER=(conda)
fi

env_exists() {
  conda env list | awk '{print $1}' | grep -qx "$1"
}

install_env() {
  local name="$1" file="$2"
  if env_exists "$name"; then
    if [ "${FORCE_ENV_UPDATE:-0}" = "1" ]; then
      log "Updating existing conda env: $name"
      "${SOLVER[@]}" env update -n "$name" -f "$file"
    else
      log "Conda env already exists: $name (set FORCE_ENV_UPDATE=1 to update)"
    fi
  else
    log "Creating conda env: $name"
    "${SOLVER[@]}" env create -f "$file"
  fi
}

log "Creating/checking rosetta environment (AmberTools, RDKit, JupyterLab)"
install_env rosetta "$REPO_DIR/environments/rosetta-linux.yml"

log "Creating/checking ncaa-qm environment (Psi4, RDKit)"
install_env ncaa-qm "$REPO_DIR/environments/ncaa-qm-linux.yml"

# ---------------------------------------------------------------------------
# 3. Paper checkout + portability patch
# ---------------------------------------------------------------------------
if [ ! -d "$NCAA_WORKFLOW_DIR/.git" ]; then
  command -v git >/dev/null 2>&1 || die "git is required"
  log "Cloning paper repo -> $NCAA_WORKFLOW_DIR"
  git clone "$NCAA_WORKFLOW_REPO" "$NCAA_WORKFLOW_DIR"
fi
if git -C "$NCAA_WORKFLOW_DIR" cat-file -e "$NCAA_WORKFLOW_COMMIT^{commit}" 2>/dev/null; then
  log "Checking out paper commit $NCAA_WORKFLOW_COMMIT"
  git -C "$NCAA_WORKFLOW_DIR" checkout "$NCAA_WORKFLOW_COMMIT" \
    || warn "could not check out $NCAA_WORKFLOW_COMMIT; using current HEAD"
else
  warn "paper commit $NCAA_WORKFLOW_COMMIT not found; using current HEAD"
fi

PATCH="$REPO_DIR/scripts/ncaa/patches/ncaa_workflow-macos.patch"
if [ -f "$PATCH" ]; then
  if git -C "$NCAA_WORKFLOW_DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
    log "Portability patch already applied"
  elif git -C "$NCAA_WORKFLOW_DIR" apply --check "$PATCH" 2>/dev/null; then
    log "Applying portability patch"
    git -C "$NCAA_WORKFLOW_DIR" apply "$PATCH"
  else
    warn "portability patch does not apply cleanly; inspect $NCAA_WORKFLOW_DIR"
  fi
fi

# ---------------------------------------------------------------------------
# 4. Rosetta source (optional but required for the prototype stage)
# ---------------------------------------------------------------------------
ROSETTA_SRC="${ROSETTA_SRC:-}"
if [ -z "$ROSETTA_SRC" ]; then
  for cand in "$HOME/rosetta/src/source" "$HOME/rosetta/main/source" \
              "$NCAA_ROOT/rosetta/source"; do
    if [ -f "$cand/scripts/python/public/molfile_to_params_polymer.py" ]; then
      ROSETTA_SRC="$cand"
      break
    fi
  done
fi
if [ -n "$ROSETTA_SRC" ]; then
  [ -f "$ROSETTA_SRC/scripts/python/public/molfile_to_params_polymer.py" ] \
    || die "ROSETTA_SRC does not look like a Rosetta source tree: $ROSETTA_SRC"
  log "Rosetta source: $ROSETTA_SRC"
else
  warn "No Rosetta source tree found.  The prototype stage needs one; every"
  warn "other stage and the published 3YM artifacts do not.  Re-run with"
  warn "ROSETTA_SRC=/path/to/rosetta/source (a licensed Rosetta download)."
fi

# ---------------------------------------------------------------------------
# 5. Environment file for interactive shells
# ---------------------------------------------------------------------------
ENV_FILE="$NCAA_ROOT/ncaa_env.sh"
{
  echo "# Generated by Rosetta-ncAA-MD-Streamlit/scripts/ncaa/install_ubuntu.sh"
  echo "export NCAA_WORKFLOW=\"$NCAA_WORKFLOW_DIR\""
  [ -n "$ROSETTA_SRC" ] && echo "export ROSETTA_SRC=\"$ROSETTA_SRC\""
  echo "export PATH=\"$REPO_DIR/scripts/ncaa/fastbin:\$PATH\""
} > "$ENV_FILE"

if [ "${NO_SHELL_RC:-0}" != "1" ] && [ -n "${HOME:-}" ]; then
  RC="$HOME/.bashrc"
  if ! grep -q 'ncAA workflow environment' "$RC" 2>/dev/null; then
    {
      echo ""
      echo "# ncAA workflow environment (managed by Rosetta-ncAA-MD-Streamlit)"
      echo "[ -f \"$ENV_FILE\" ] && source \"$ENV_FILE\""
    } >> "$RC"
    log "Added $ENV_FILE to $RC"
  fi
fi

# ---------------------------------------------------------------------------
# 6. Verify
# ---------------------------------------------------------------------------
log "Environment doctor"
conda activate rosetta
python "$REPO_DIR/scripts/ncaa/ncaa_pipeline.py" --stage doctor || true

cat <<EOF

==========================================================================
ncAA workflow installed.

  repo:          $REPO_DIR
  paper repo:    $NCAA_WORKFLOW_DIR
  env file:      $ENV_FILE
  rosetta env:   conda activate rosetta
  QM env:        conda activate ncaa-qm

Quick start:
  conda activate rosetta
  cd "$REPO_DIR"
  python scripts/ncaa/ncaa_pipeline.py run \\
    --name 3YM \\
    --input "$NCAA_WORKFLOW_DIR/code/examples/inputs/3YM-Fmoc.smiles" \\
    --protecting-groups fmoc --parent-aa TYR \\
    --n-confs 10 --n-resp 5 --jobs 2 --threads 2

Every stage can also be run alone:
  --stage prototype|minimize|conformers|qm|resp|validate|publish|doctor

Notes:
  * Psi4 is CPU-only.  A GPU does not accelerate this workflow; use the GPU
    for other MD/QM engines, not for these HF/6-31G(d) ESP calculations.
  * The prototype stage needs ROSETTA_SRC (licensed Rosetta source).
  * Reusable results are published to params/ncaa/<NAME>/.
==========================================================================
EOF
