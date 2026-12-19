# The PyMOL link (`PyMOLMover`)

Set up from <https://www.pyrosetta.org/documentation/pymol_mover-tutorial>,
adapted to what actually ships in **PyRosetta 2026.47** and **PyMOL 3.1**.
Verified end-to-end on 2026-11-29.

## What runs

```
PyRosetta process                      PyMOL process
──────────────                         ─────────────
PyMOLMover().apply(pose)  ──UDP:65000──▶  PyMOLRosettaServer.py
   PDB text, chunked                      PR_UDPServer thread
   max packet 7678 B                      cmd.read_pdbstr → object
```

The receiver is a plugin bundled *inside* PyRosetta. There is nothing to
download:

```
$PREFIX/lib/python3.12/site-packages/pyrosetta/PyMOLRosettaServer.py
```

Running it in PyMOL is enough — the file's last lines call
`start_rosetta_server('127.0.0.1', 65000)` itself, so the listener comes up as a
side effect. (The tutorial names the file `PyMOLPyRosettaServer.py`; that is the
title inside this file, not its filename.)

## Use it

Open PyMOL however you normally would. `~/.pymolrc` contains the tutorial's
recommended one-liner, so the link is up as soon as PyMOL starts:

```
run /opt/homebrew/Caskroom/miniforge/base/envs/rosetta/lib/python3.12/site-packages/pyrosetta/PyMOLRosettaServer.py
```

Then, from a notebook or a script:

```python
import pyrosetta; pyrosetta.init("-mute all")
from pyrosetta import pose_from_sequence, Pose, PyMOLMover

pose = pose_from_sequence("ACDEFGHIKLMNPQRSTVWY", "fa_standard")
pmm = PyMOLMover()
pmm.apply(pose)
```

If you prefer no `.pymolrc`, do it by hand once per session: type `run <that
path>` on PyMOL's command line.

### Setting it up on a new machine

Nothing is hardcoded; find the file in the environment and point at it:

```bash
PREFIX=$(conda info --base)/envs/rosetta
SERVER=$(ls "$PREFIX"/lib/python*/site-packages/pyrosetta/PyMOLRosettaServer.py | head -1)
printf 'run %s\n' "$SERVER" >> ~/.pymolrc
```

`pymolrc.example` in the repository is the same line with `<ENV>` as a
placeholder, for copying by hand. If `~/.pymolrc` already exists, append rather
than overwrite. Remove the line to opt out; PyMOL then starts without a
listener.

The mover is fire-and-forget UDP: with no listener, `apply()` returns normally
and the pose is dropped. The `.pymolrc` line is what removes that failure mode.

Check the link without a window:

```bash
bash scripts/verify-pymol-mover.sh        # prints PASS: object 'ACDEFGHI' with 327 atoms
```

Worked examples for colouring, state history and the observer:
[`notebooks/01-pymol-mover.ipynb`](../notebooks/01-pymol-mover.ipynb).

## The tutorial's API, as it exists here

Four things in the tutorial no longer work verbatim. All four were tested:

| Tutorial | 2026.47 | Why |
|---|---|---|
| `from rosetta import *` | `from pyrosetta import *` | the old top-level package is gone |
| `PyMOL_Mover()` | `PyMOLMover()` | renamed; no alias is exported |
| `PyMOL_Observer()` + `pyobs.add_observer(pose)` | `PyMOLObserver()`, `add_type(ObserverType.energy_observer)`, `attach_to(pose)`, `obs.pymol()` | `add_observer` does not exist; `pymol` is a method, not an attribute |
| `pymover.link.udp_ip = "127.0.0.1"` | `PyMOLMover("127.0.0.1", 65000)` | `UDPSocketClient` exposes `get_address()` / `get_port()` only — no setters |

Also, `PyMOLMover()` must be constructed **after** `pyrosetta.init()`. Before
it, this build aborts with:

```
Assertion `active( key )` failed.
.../utility/keys/SmallKeyVector.hh line: 519
```

`send_energy(pose, term)` still takes a `ScoreType`, so import it
(`from pyrosetta.rosetta.core.scoring import fa_atr`) rather than using the bare
name `fa_atr` the tutorial shows.

## Verified

On this machine, arm64, PyMOL 3.1.0, PyRosetta 2026.47:

| Check | Result |
|---|---|
| `apply(pose)` → object in PyMOL | ✅ object `ACDEFGHI`, 327 atoms |
| `send_energy(pose)` and `send_energy(pose, fa_atr)` | ✅ no error, colour sent |
| `update_energy(True)` + `energy_type(fa_atr)` then `apply` | ✅ |
| `keep_history(True)` → states | ✅ states went 1 → 2 → 3 across three sends |
| `PyMOLObserver` fires on scoring | ✅ two `sfxn(pose)` calls → two updates |
| GUI PyMOL (the real workflow) | ✅ object appeared in the live window |
| Headless PyMOL (`pymol -cq`) with the shipped auto-start | ❌ **hangs** — see below |

## Headless PyMOL deadlocks — do not "fix" it by waiting

`start_rosetta_server()` starts `main()` on a daemon thread, and `main()` calls
`pymol.cmd` functions. In GUI PyMOL the main thread services the event loop and
this works. In `-cq` mode there is no event loop, so the first `cmd` call from
the server thread never returns.

Evidence: a driver that wrapped `PR_PyMOLServer.process_packet` printed
`packet received 5666 bytes` and then nothing — no exception, no object, 30 s
later still blocked. The listener *was* bound (`lsof -nP -iUDP:65000` showed
`UDP 127.0.0.1:65000`), so the packet arrived and the deadlock was inside the
thread.

`scripts/verify-pymol-mover.sh` works around it by cutting the plugin's
auto-start lines and calling `main()` **in the main thread**. That is fine for a
test; for real work, use the GUI.

If a headless render is ever needed, the same trick applies: exec the plugin
without its tail, then call `main(ip, port)` on the thread that owns PyMOL.

## A different port, or another machine

The plugin registers `start_rosetta_server` as a PyMOL command:

```
start_rosetta_server 127.0.0.1 65001
```

or, to accept connections from another host, the address that host will use
(`start_rosetta_server 0.0.0.0 65000`; macOS will ask whether to allow incoming
connections). Then point the mover at it:

```python
pymover = PyMOLMover("192.168.1.20", 65000)
```

Only one process can bind 65000. With the `.pymolrc` line in place, a second
PyMOL session prints a `StartUpError` from its server thread and keeps running
without a listener — harmless, but the first window is the one that receives.

## Files

| File | Role |
|---|---|
| `~/.pymolrc` | one line: `run .../pyrosetta/PyMOLRosettaServer.py` (installed from `pymolrc.example`) |
| `scripts/verify-pymol-mover.sh` | headless end-to-end check |
| `notebooks/01-pymol-mover.ipynb` | worked examples and the API mapping |

`.pymolrc` runs on *every* PyMOL launch, including headless renders, where the
server thread is harmless as long as nothing is sent to it. To opt out, delete
the file and type the `run` line by hand when you want the link.
