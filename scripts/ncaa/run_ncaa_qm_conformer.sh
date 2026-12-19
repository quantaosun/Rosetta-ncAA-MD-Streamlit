#!/bin/bash
# Run one ncAA conformer through Psi4 geometry optimization and ESP.
# Skips stages whose outputs already exist, so reruns are cheap.
#
# Environment knobs:
#   NCAA_QM_PYTHON  python with Psi4 (default: python on PATH)
#   NCAA_OPT_BASIS  geometry basis (default 3-21G)
#   NCAA_ESP_BASIS  ESP basis (default 6-31G*; auto-switches to def2-SVP for Z>36)
#   NCAA_CHARGE     net formal charge (default 0; overridden by --charge)
#   NCAA_MULT       spin multiplicity (default 1; overridden by --mult)
#   NCAA_QM_THREADS threads per job (default 2)
#   NCAA_QM_MEMORY  Psi4 memory (default "3 GB")
#   NCAA_QM_MAXITER optimization steps (default 200)
#
# Usage: run_ncaa_qm_conformer.sh conf0003.xyz [--charge 1 --mult 1 ...]
set -u

ADAPTERS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${NCAA_QM_PYTHON:-python}"
OPT_BASIS="${NCAA_OPT_BASIS:-3-21G}"
ESP_BASIS="${NCAA_ESP_BASIS:-6-31G*}"
CHARGE="${NCAA_CHARGE:-0}"
MULT="${NCAA_MULT:-1}"
THREADS="${NCAA_QM_THREADS:-2}"
MEMORY="${NCAA_QM_MEMORY:-3 GB}"
MAXITER="${NCAA_QM_MAXITER:-200}"

xyz="$1"; shift
base="${xyz%.xyz}"

# Extract --charge / --mult if passed on CLI so both opt and ESP receive them.
OPT_EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --charge) CHARGE="$2"; shift 2 ;;
        --mult) MULT="$2"; shift 2 ;;
        *) OPT_EXTRA+=("$1"); shift ;;
    esac
done

if [ ! -s "${base}.opt.xyz" ] || [ ! -s "${base}.opt.e" ]; then
    "$PY" "${ADAPTERS}/psi4_opt.py" "$xyz" \
        --charge "$CHARGE" --mult "$MULT" \
        --threads "$THREADS" --memory "$MEMORY" \
        --basis "$OPT_BASIS" --maxiter "$MAXITER" \
        --convergence gau "${OPT_EXTRA[@]}" \
        || exit 1
fi

if [ ! -s "${base}.opt.esp.dat" ]; then
    "$PY" "${ADAPTERS}/psi4_esp.py" "${base}.opt.xyz" \
        --charge "$CHARGE" --mult "$MULT" \
        --threads "$THREADS" --memory "$MEMORY" --basis "$ESP_BASIS" \
        || exit 1
fi
