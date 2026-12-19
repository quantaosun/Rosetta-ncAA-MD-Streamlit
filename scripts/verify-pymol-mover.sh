#!/usr/bin/env bash
# End-to-end check of the PyRosetta -> PyMOL link, without opening a window.
#
#   bash scripts/verify-pymol-mover.sh
#
# Starts PyMOL headless, sends one pose over UDP 65000, and asserts the object
# arrived. Exits 0 on success.
#
# Note: the shipped plugin starts its server on a background thread, and in
# headless PyMOL (-cq) the first pymol.cmd call from that thread blocks. This
# harness therefore serves in the *main* thread by cutting the plugin's
# auto-start lines. In GUI PyMOL the thread version works normally — that is
# the path the launcher uses.

set -euo pipefail

ENV_NAME=${ROSETTA_ENV:-rosetta}
if [ -n "${ROSETTA_PREFIX:-}" ]; then
    PREFIX=$ROSETTA_PREFIX
else
    PREFIX=$(conda info --base)/envs/$ENV_NAME
fi
PY=$PREFIX/bin/python
PYMOL=$PREFIX/bin/pymol
SERVER=$( { find "$PREFIX"/lib/python*/site-packages/pyrosetta \
              -maxdepth 1 -name PyMOLRosettaServer.py 2>/dev/null || true; } | head -n1 )

for f in "$PY" "$PYMOL"; do
    [ -x "$f" ] || { echo "missing $f" >&2; exit 1; }
done
[ -n "$SERVER" ] || { echo "missing PyMOLRosettaServer.py in $PREFIX" >&2; exit 1; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/driver.py" <<'PY'
import json, os, sys, threading
from pymol import cmd

SERVER = os.environ["SERVER"]
src = open(SERVER).read()
exec(compile(src[:src.index("# Begin server connection.")], SERVER, "exec"), globals())

def watchdog():
    print("watchdog: no packet in 40 s, giving up", flush=True)
    os._exit(3)
threading.Timer(40, watchdog).start()

Klass = PR_PyMOLServer
_orig = Klass.process_packet
def logged(self, packet):
    _orig(self, packet)
    data = {"objects": cmd.get_names("objects"), "atoms": cmd.count_atoms("all")}
    json.dump(data, open(os.environ["OUT"], "w"))
    print("driver: received", data, flush=True)
    cmd.quit()
Klass.process_packet = logged

print("driver: serving on 127.0.0.1:65000 (main thread)", flush=True)
main("127.0.0.1", 65000)
PY

cat > "$TMP/sender.py" <<'PY'
import pyrosetta
pyrosetta.init("-mute all")
from pyrosetta import pose_from_sequence, PyMOLMover
pose = pose_from_sequence("ACDEFGHIKLMNPQRSTVWY", "fa_standard")
PyMOLMover().apply(pose)
print("sender: sent", pose.size(), "residues")
PY

# HOME is redirected so PyMOL does not read ~/.pymolrc: that file auto-starts
# the threaded server, which would hold 65000 and block our main-thread server.
echo "starting headless PyMOL ..."
HOME=$TMP SERVER=$SERVER OUT=$TMP/result.json "$PYMOL" -cq "$TMP/driver.py" > "$TMP/pymol.log" 2>&1 &
PYPID=$!

sleep 5
echo "sending one pose ..."
"$PY" "$TMP/sender.py" 2>&1 | grep '^sender:' || true

wait $PYPID || true
grep '^driver:' "$TMP/pymol.log" || true

"$PY" - "$TMP/result.json" <<'CHECK'
import json, sys
try:
    data = json.load(open(sys.argv[1]))
except Exception:
    print("FAIL: PyMOL received nothing"); sys.exit(1)
if not data["objects"] or data["atoms"] <= 0:
    print("FAIL: empty object received"); sys.exit(1)
print("PASS: object %r with %d atoms" % (data["objects"][0], data["atoms"]))
CHECK
