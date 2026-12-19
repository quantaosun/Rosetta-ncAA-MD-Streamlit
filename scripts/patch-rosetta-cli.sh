#!/usr/bin/env bash
# (Re)create the activation hook that makes the rosetta-cli binaries runnable.
#
# The conda `rosetta` package ships its dylibs in $PREFIX/bin but the binaries
# record an absolute build-machine path for them:
#   /Volumes/scratch/w/rosetta/commits/rosetta/source/build/.../libdevel.dylib
# which does not exist on any user machine. Setting DYLD_LIBRARY_PATH to
# $PREFIX/bin lets dyld resolve them by leaf name.
#
# This is done with an activation hook rather than `install_name_tool` patching
# so that a package reinstall cannot silently undo it.
#
# Run: bash scripts/patch-rosetta-cli.sh

set -euo pipefail
C=${1:-/opt/homebrew/Caskroom/miniforge/base/envs/rosetta-cli}

[ -d "$C/bin" ] || { echo "no such env: $C" >&2; exit 1; }

mkdir -p "$C/etc/conda/activate.d" "$C/etc/conda/deactivate.d"

cat > "$C/etc/conda/activate.d/rosetta-cli.sh" <<'EOF'
#!/bin/sh
export _ROSETTA_CLI_OLD_DYLD="${DYLD_LIBRARY_PATH:-}"
export DYLD_LIBRARY_PATH="$CONDA_PREFIX/bin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
EOF

cat > "$C/etc/conda/deactivate.d/rosetta-cli.sh" <<'EOF'
#!/bin/sh
if [ -n "${_ROSETTA_CLI_OLD_DYLD:-}" ]; then
    export DYLD_LIBRARY_PATH="$_ROSETTA_CLI_OLD_DYLD"
else
    unset DYLD_LIBRARY_PATH
fi
unset _ROSETTA_CLI_OLD_DYLD
EOF

echo "hook written under $C/etc/conda/{activate,deactivate}.d/"
echo "verify with:  conda activate rosetta-cli && rosetta_scripts -help | head -3"
