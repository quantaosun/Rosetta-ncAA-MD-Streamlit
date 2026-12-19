#!/usr/bin/env bash
# Portable installer: local Rosetta / PyRosetta stack for macOS or Linux.
#
#   bash scripts/setup.sh --dry-run          # show what would happen
#   bash scripts/setup.sh                    # interactive, asks before each stage
#   bash scripts/setup.sh --yes              # unattended
#   bash scripts/setup.sh --yes --no-cli     # skip the C++ application suite
#   bash scripts/setup.sh --yes --local-pkg ~/rosetta/downloads/pyrosetta-*.conda
#
# Two ways to get PyRosetta:
#   online (default)  conda resolves and downloads from conda.rosettacommons.org.
#                     Slower on that host (~15 KB/s per connection for us), but
#                     conda verifies every package against the channel's sha256.
#   --local-pkg FILE  side-load a verified archive, for when the channel is
#                     unusable. The file is checked against checksums.tsv before
#                     use and refused if the hash is unknown (override: --force).
#
# Uses `conda`, never `mamba`: libmamba 2.x mis-extracted the 1.4 GB PyRosetta
# .conda on macOS arm64 ("Truncated ZIP file data" on a file whose hash matched
# the channel). conda's Python extractor is unaffected. See docs/decision-log.md.

set -euo pipefail

# ------------------------------------------------------------------ config
VERSION="2026.47"
COMMIT="d19ea13282393aafe3e4e22e35e6bec8d2230c34"
PYVER="3.12"
RC_CHANNEL="https://conda.rosettacommons.org"
ENV_NAME="rosetta"
CLI_ENV="rosetta-cli"
WORK="$HOME/rosetta"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CHECKSUMS="$REPO/checksums.tsv"

MODE="online"; LOCAL_PKG=""; LOCAL_PKG_CLI=""; FORCE=0; ASSUME_YES=0; DRY=0
DO_CLI=1; DO_GAFF=1; DO_PYMOL=1; DO_SOURCE=1

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [ $# -gt 0 ]; do
    case "$1" in
        --local-pkg)  LOCAL_PKG=${2:?}; MODE=local; shift 2 ;;
        --local-pkg-cli) LOCAL_PKG_CLI=${2:?}; shift 2 ;;
        --env)        ENV_NAME=$2; shift 2 ;;
        --cli-env)    CLI_ENV=$2; shift 2 ;;
        --no-cli)     DO_CLI=0; shift ;;
        --no-gaff)    DO_GAFF=0; shift ;;
        --no-pymol)   DO_PYMOL=0; shift ;;
        --no-source)  DO_SOURCE=0; shift ;;
        --force)      FORCE=1; shift ;;
        --yes|-y)     ASSUME_YES=1; shift ;;
        --dry-run)    DRY=1; shift ;;
        -h|--help)    usage ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

# ------------------------------------------------------------- environment
OS=$(uname -s); ARCH=$(uname -m)
case "$OS/$ARCH" in
    Darwin/arm64)              PLATFORM=osx-arm64 ;;
    Linux/x86_64|Linux/amd64)  PLATFORM=linux-64 ;;
    Linux/aarch64|Linux/arm64) PLATFORM=linux-aarch64 ;;
    *) echo "unsupported platform: $OS/$ARCH" >&2; exit 1 ;;
esac

CONDA=$(command -v conda || true)
[ -n "$CONDA" ] || { echo "conda not found on PATH. Install miniforge first." >&2; exit 1; }
CONDA_BASE=$("$CONDA" info --base)
PREFIX="$CONDA_BASE/envs/$ENV_NAME"
CLI_PREFIX="$CONDA_BASE/envs/$CLI_ENV"

LOG="$WORK/logs"; mkdir -p "$LOG"
STAMP=$(date '+%Y%m%d-%H%M%S')
STATUS="$LOG/setup-$STAMP.log"

say()  { printf '%s\n' "$*" | tee -a "$STATUS"; }
step() { say ""; say "=== $* ==="; }
run()  {
    say "+ $*"
    [ "$DRY" = 1 ] && return 0
    "$@" >> "$STATUS" 2>&1
}
confirm() {
    [ "$ASSUME_YES" = 1 ] || [ "$DRY" = 1 ] && return 0
    printf '%s [y/N] ' "$1"
    read -r a; case "$a" in y|Y) return 0 ;; *) return 1 ;; esac
}

step "plan"
say "platform      : $PLATFORM ($OS/$ARCH)"
say "conda base    : $CONDA_BASE"
say "rosetta env   : $PREFIX      (PyRosetta, python $PYVER)"
say "cli env       : $CLI_PREFIX  (C++ applications)"
say "version pin   : $VERSION  commit $COMMIT"
say "pyrosetta via : $MODE"
say "stages        : A=core$( [ $DO_GAFF = 1 ] && echo " B=gaff")$( [ $DO_PYMOL = 1 ] && echo " C=pymol")$( [ $DO_CLI = 1 ] && echo " D=cli")$( [ $DO_SOURCE = 1 ] && echo " E=source") F=jupyter"
say "log           : $STATUS"
confirm "Proceed?" || { say "aborted"; exit 0; }

# --------------------------------------------------------- checksum helper
sha256_of() {   # sha256_of <file>  — macOS has shasum, Linux has sha256sum
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

verify_local() {   # verify_local <file>
    local f=$1
    [ -f "$f" ] || { say "missing file: $f"; return 1; }
    local want
    want=$(awk -v p="$PLATFORM" -v n="$(basename "$f")" \
              '$1==p && $2==n {print $4}' "$CHECKSUMS" 2>/dev/null | head -1)
    if [ -z "$want" ]; then
        if [ "$FORCE" = 1 ]; then
            say "WARNING: no checksum on file for $(basename "$f"); proceeding (--force)"
            return 0
        fi
        say "REFUSED: $(basename "$f") has no entry in checksums.tsv for $PLATFORM."
        say "         Add it, or pass --force if you trust the source."
        return 1
    fi
    local got; got=$(sha256_of "$f")
    if [ "$got" != "$want" ]; then
        say "REFUSED: sha256 mismatch for $(basename "$f")"
        say "         want $want"
        say "         got  $got"
        return 1
    fi
    say "sha256 verified: $(basename "$f")"
}

# ------------------------------------------------------------- stage A
step "Stage A — $ENV_NAME (PyRosetta + JupyterLab + chemistry basics)"

if [ "$MODE" = local ]; then
    verify_local "$LOCAL_PKG" || exit 1
    run "$CONDA" create -n "$ENV_NAME" -c conda-forge --solver=libmamba \
        python="$PYVER" jupyterlab ipykernel ipywidgets rdkit openbabel py3dmol -y
    # conda 26 refuses to mix names with explicit files, so the package goes in
    # on its own, after the environment exists.
    run "$CONDA" install -n "$ENV_NAME" "$LOCAL_PKG" -y
else
    run "$CONDA" create -n "$ENV_NAME" -c "$RC_CHANNEL" -c conda-forge \
        --solver=libmamba python="$PYVER" "pyrosetta=$VERSION" \
        jupyterlab ipykernel ipywidgets rdkit openbabel py3dmol -y
fi
run "$CONDA" install -n "$ENV_NAME" -c conda-forge decorator -y   # viewer dependency

# ------------------------------------------------------------- stage B
if [ "$DO_GAFF" = 1 ]; then
    step "Stage B — GAFF / energetics layer"
    run "$CONDA" install -n "$ENV_NAME" -c conda-forge --solver=libmamba \
        ambertools openmm parmed openff-toolkit -y
fi

# ------------------------------------------------------------- stage C
if [ "$DO_PYMOL" = 1 ]; then
    step "Stage C — PyMOL"
    run "$CONDA" install -n "$ENV_NAME" -c conda-forge --solver=libmamba \
        "pymol-open-source=3.1" -y
fi

# ------------------------------------------------------------- stage D
if [ "$DO_CLI" = 1 ]; then
    step "Stage D — C++ application suite in $CLI_ENV"
    if [ -n "$LOCAL_PKG_CLI" ]; then
        verify_local "$LOCAL_PKG_CLI" || exit 1
        run "$CONDA" create -n "$CLI_ENV" -c conda-forge --solver=libmamba python="$PYVER" -y
        run "$CONDA" install -n "$CLI_ENV" "$LOCAL_PKG_CLI" -y
    else
        run "$CONDA" create -n "$CLI_ENV" -c "$RC_CHANNEL" -c conda-forge \
            --solver=libmamba python="$PYVER" "rosetta=$VERSION" -y
    fi
    # The macOS binaries record the builder's absolute dylib path; the libraries
    # ship beside them, so the loader path is supplied by an activation hook.
    if [ "$DRY" = 0 ] && [ -d "$CLI_PREFIX" ]; then
        mkdir -p "$CLI_PREFIX/etc/conda/activate.d" "$CLI_PREFIX/etc/conda/deactivate.d"
        cat > "$CLI_PREFIX/etc/conda/activate.d/rosetta-cli.sh" <<'HOOK'
#!/bin/sh
if [ "$(uname -s)" = Darwin ]; then
    export _ROSETTA_CLI_OLD_DYLD="${DYLD_LIBRARY_PATH:-}"
    export DYLD_LIBRARY_PATH="$CONDA_PREFIX/bin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
else
    export _ROSETTA_CLI_OLD_LD="${LD_LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="$CONDA_PREFIX/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
HOOK
        cat > "$CLI_PREFIX/etc/conda/deactivate.d/rosetta-cli.sh" <<'HOOK'
#!/bin/sh
if [ -n "${_ROSETTA_CLI_OLD_DYLD:-}" ]; then export DYLD_LIBRARY_PATH="$_ROSETTA_CLI_OLD_DYLD"; else unset DYLD_LIBRARY_PATH; fi
if [ -n "${_ROSETTA_CLI_OLD_LD:-}" ]; then export LD_LIBRARY_PATH="$_ROSETTA_CLI_OLD_LD"; else unset LD_LIBRARY_PATH; fi
unset _ROSETTA_CLI_OLD_DYLD _ROSETTA_CLI_OLD_LD
HOOK
        say "activation hook written into $CLI_PREFIX/etc/conda/"
    fi
fi

# ------------------------------------------------------------- stage E
if [ "$DO_SOURCE" = 1 ]; then
    step "Stage E — read-only source tree at $COMMIT (no build)"
    if [ -d "$WORK/src/.git" ]; then
        say "already present: $WORK/src"
    else
        run git clone --filter=blob:none --no-checkout \
            https://github.com/RosettaCommons/rosetta "$WORK/src"
        run git -C "$WORK/src" sparse-checkout init --cone
        run git -C "$WORK/src" sparse-checkout set \
            source/scripts/python/public source/src/python/PyRosetta/src
        run git -C "$WORK/src" checkout "$COMMIT"
    fi
fi

# ------------------------------------------------------------- stage F
step "Stage F — Jupyter kernel + launcher"
run "$PREFIX/bin/python" -m ipykernel install --user --name "$ENV_NAME" \
    --display-name "Rosetta (py${PYVER/./})"
if [ "$DRY" = 0 ]; then
    mkdir -p "$WORK/notebooks"
    cat > "$WORK/launch.sh" <<LAUNCH
#!/usr/bin/env bash
exec "$PREFIX/bin/jupyter" lab --notebook-dir="$WORK/notebooks" "\$@"
LAUNCH
    chmod +x "$WORK/launch.sh"
    say "launcher: $WORK/launch.sh"
    say "PyMOL link: add this line to ~/.pymolrc"
    say "  run $PREFIX/lib/python$PYVER/site-packages/pyrosetta/PyMOLRosettaServer.py"
fi

# ------------------------------------------------------------- verify
step "Verification"
if [ "$DRY" = 0 ]; then
    "$PREFIX/bin/python" - <<'PY' 2>&1 | tee -a "$STATUS"
import pyrosetta
pyrosetta.init("-mute all")
from pyrosetta import pose_from_sequence
p = pose_from_sequence("ACDEFGHIKLMNPQRSTVWY")
print("pyrosetta:", pyrosetta.version())
print("pose size:", p.size())
import pyrosetta.rosetta.protocols.cyclic_peptide as cp
print("cyclic_peptide symbols:", len([x for x in dir(cp) if not x.startswith('_')]))
PY
    [ "$DO_CLI" = 1 ] && [ -x "$CLI_PREFIX/bin/rosetta_scripts" ] && {
        DYLD_LIBRARY_PATH="$CLI_PREFIX/bin" LD_LIBRARY_PATH="$CLI_PREFIX/bin" \
            "$CLI_PREFIX/bin/rosetta_scripts" -help 2>&1 | head -3 | tee -a "$STATUS"
    }
fi

# ------------------------------------------------------------- record
if [ "$DRY" = 0 ]; then
    step "Recording"
    mkdir -p "$REPO/environments"
    "$CONDA" env export -n "$ENV_NAME" --no-builds > "$REPO/environments/environment.yml"
    say "wrote environments/environment.yml"
    bash "$REPO/scripts/space-report.sh" > "$LOG/space-report.md" 2>&1 && \
        say "wrote $LOG/space-report.md"
fi

step "done"
say "activate the python side with:  $PREFIX/bin/jupyter lab"
say "activate the CLI side with   :  conda activate $CLI_ENV"
say "full log: $STATUS"
