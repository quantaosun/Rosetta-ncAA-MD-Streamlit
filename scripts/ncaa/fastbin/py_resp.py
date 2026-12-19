#!/usr/bin/env python3
"""
Drop-in front-end for AmberTools' ``py_resp.py`` inside the ncAA workflow.

Repairs three mismatches between the paper's ``5_resp.sh`` and AmberTools'
``py_resp.py``:
1. **ESP file (``-e``):** Converts atom and ESP coordinates from Angstrom to
   Bohr, using fixed-width Fortran `2I5` header parsing (`line[0:5], line[5:10]`)
   with whitespace fallback so 5-digit `nesp` (>= 10,000 points) works safely
   without breaking AmberTools' `int(line[0:5]), int(line[5:10])` reader.
2. **Stage-1 qin file (``-q``):** Converts flat `atm elem ivary charge` rows
   into `py_resp.py`'s `%FLAG` restart (qout) format with coordinates properly
   scaled into Bohr (matching the atomic-units header).
3. **Stage-2 intra-molecular symmetry (optional via ``NCAA_SYM_SDF``):** If
   `5_resp.sh` cleared Stage-2 `ivary` symmetry pointers to `0`, optionally
   injects RDKit `CanonicalRankAtoms(breakTies=False)` equivalence pointers
   for non-cap Stage-2 atoms so symmetric `-CH3`/`-CH2-`/`-CF3`/aryl atoms
   receive equal fitted charges.

Environment:
  NCAA_REAL_PY_RESP   path to real ``py_resp.py``
  NCAA_ESP_UNITS      ``angstrom`` (default) or ``bohr``
  NCAA_SYM_SDF        optional SDF path for Stage-2 intra-molecular symmetry
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

ANG_TO_BOHR = 1.8897261254578281


# --------------------------------------------------------------------------
# ESP file: 2I5-safe reader & Angstrom -> Bohr writer
# --------------------------------------------------------------------------
def _parse_esp_header(line: str) -> tuple[int, int]:
    """Parse Fortran 2I5 header safely even when nesp >= 10000 merges fields."""
    parts = line.split()
    if len(parts) >= 2:
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            pass
    if len(line) >= 10:
        return int(line[0:5]), int(line[5:10])
    raise ValueError(f"Unparseable ESP header line: {line!r}")


def read_esp(path: str):
    """Return a list of (natoms, nesp, atom_lines, point_lines)."""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        nat, nesp = _parse_esp_header(lines[i])
        atoms = [lines[i + 1 + j].split() for j in range(nat)]
        points = [lines[i + 1 + nat + j].split() for j in range(nesp)]
        blocks.append((nat, nesp, atoms, points))
        i += 1 + nat + nesp
    if not blocks:
        raise SystemExit(f"py_resp shim: no ESP blocks found in {path}")
    return blocks


def write_esp(path: str, blocks, scale: float) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for nat, nesp, atoms, points in blocks:
            if nat > 99999 or nesp > 99999:
                raise SystemExit(
                    f"py_resp shim: nat={nat}, nesp={nesp} exceeds AmberTools 2I5 limit (99999)"
                )
            # AmberTools py_resp.py strictly reads int(line[0:5]), int(line[5:10]).
            fh.write(f"{nat:5d}{nesp:5d}\n")
            for a in atoms:
                x, y, z = (float(a[k]) * scale for k in range(3))
                tail = (" " + " ".join(a[3:])) if len(a) > 3 else ""
                fh.write(f"{x:16.7E}{y:16.7E}{z:16.7E}{tail}\n")
            for p in points:
                v = float(p[0])
                x, y, z = (float(p[k]) * scale for k in range(1, 4))
                fh.write(f"{v:16.7E}{x:16.7E}{y:16.7E}{z:16.7E}\n")


# --------------------------------------------------------------------------
# qin file: flat 4-column -> py_resp qout (restart) format (Bohr coords)
# --------------------------------------------------------------------------
def is_qout(path: str) -> bool:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return "%FLAG ATOM CHRG" in fh.read()


def parse_flat_qin(path: str):
    rows = []
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        tok = line.split()
        if len(tok) < 4:
            continue
        try:
            rows.append((int(tok[0]), int(tok[1]), int(tok[2]), float(tok[3])))
        except ValueError:
            continue
    if not rows:
        raise SystemExit(f"py_resp shim: no numeric rows in qin {path}")
    return rows


def read_nmol(path: str | None) -> int:
    if not path:
        return 1
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        m = re.search(r"\bnmol\s*=\s*(\d+)", line)
        if m:
            return int(m.group(1))
    return 1


def write_qout(path: str, rows, blocks, nmol: int, coord_scale: float) -> None:
    total = sum(b[0] for b in blocks)
    if len(rows) != total:
        raise SystemExit(
            f"py_resp shim: qin has {len(rows)} charge rows but the ESP file "
            f"has {total} atoms"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("All values are reported in atomic units\n")
        pos = 0
        for imol in range(nmol):
            nat, _nesp, atoms, _points = blocks[imol]
            chunk = rows[pos:pos + nat]
            pos += nat
            fh.write("%FLAG TITLE\n")
            fh.write(f" molecule {imol + 1}: ncaa\n")
            fh.write("\n%FLAG ATOM CRD: I4,3E16.7\n")
            fh.write(" atm.no      X               Y               Z\n")
            for j, a in enumerate(atoms):
                x, y, z = (float(a[k]) * coord_scale for k in range(3))
                fh.write(f"{imol * nat + j + 1:4d}{x:16.7E}{y:16.7E}{z:16.7E}\n")
            fh.write("\n%FLAG ATOM CHRG: 2(I4,X7),I4,X2,E16.7\n")
            fh.write(" atm.no   element.no   ivary      q(opt)\n")
            for atm, elem, ivary, q in chunk:
                fh.write(f"{atm:4d}       {elem:4d}       {ivary:4d}  {q:16.7E}\n")
            fh.write("\n")


# --------------------------------------------------------------------------
# Stage-2 intra-molecular symmetry safeguard
# --------------------------------------------------------------------------
def _inject_stage2_symmetry(inp_path: str, sdf_path: str) -> str | None:
    """If Stage-2 input has all non-cap ivary==0, apply RDKit symmetry pointers."""
    if "stage2" not in os.path.basename(inp_path).lower():
        return None
    try:
        from pyresp_gen import compute_stage2_ivary
    except Exception:
        here = os.path.dirname(os.path.realpath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        try:
            from pyresp_gen import compute_stage2_ivary
        except Exception:
            return None

    lines = open(inp_path, encoding="utf-8", errors="replace").read().splitlines()
    # Check if any positive ivary already exists; if so, leave untouched.
    out = list(lines)
    i = 0
    modified = False
    while i < len(out):
        m = re.match(r"^\s*(-?\d+)\s+(\d+)\s*$", out[i])
        if m and i > 0 and not out[i - 1].strip().startswith("&"):
            natoms = int(m.group(2))
            if i + natoms < len(out):
                block = out[i + 1:i + 1 + natoms]
                parsed = []
                ok_block = True
                for bl in block:
                    p = bl.split()
                    if len(p) == 2 and p[0].isdigit() and re.fullmatch(r"-?\d+", p[1]):
                        parsed.append((int(p[0]), int(p[1])))
                    else:
                        ok_block = False
                        break
                if ok_block and parsed:
                    if not any(iv > 0 for _, iv in parsed):
                        sym_ivary = compute_stage2_ivary(sdf_path, natoms)
                        frozen = {k + 1 for k, (_, iv) in enumerate(parsed) if iv == -1}
                        for k, (z, iv) in enumerate(parsed):
                            if iv == 0 and sym_ivary[k] > 0 and sym_ivary[k] not in frozen:
                                out[i + 1 + k] = f"    {z}    {sym_ivary[k]}"
                                modified = True
                    i += 1 + natoms
                    continue
        i += 1

    if not modified:
        return None
    fd, tmp = tempfile.mkstemp(prefix="ncaa_stage2_sym_", suffix=".in")
    os.close(fd)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    return tmp


# --------------------------------------------------------------------------
def real_py_resp() -> str:
    override = os.environ.get("NCAA_REAL_PY_RESP")
    if override:
        return override
    me = os.path.realpath(__file__)
    candidates = []
    for d in os.environ.get("PATH", "").split(os.pathsep):
        candidates.append(os.path.join(d, "py_resp.py"))
    candidates.append(os.path.join(os.path.dirname(sys.executable), "py_resp.py"))
    for cand in candidates:
        if os.path.isfile(cand) and os.path.realpath(cand) != me:
            return cand
    raise SystemExit(
        "py_resp shim: cannot find the real py_resp.py on PATH; set "
        "NCAA_REAL_PY_RESP"
    )


def arg_value(argv: list[str], flag: str) -> str | None:
    if flag in argv:
        k = argv.index(flag)
        if k + 1 < len(argv):
            return argv[k + 1]
    return None


def replace_arg(argv: list[str], flag: str, value: str) -> None:
    k = argv.index(flag)
    argv[k + 1] = value


def main() -> int:
    argv = list(sys.argv[1:])
    inp = arg_value(argv, "-i")
    esp = arg_value(argv, "-e")
    qin = arg_value(argv, "-q")
    temps: list[str] = []

    units = os.environ.get("NCAA_ESP_UNITS", "angstrom").strip().lower()
    scale = 1.0 if units == "bohr" else ANG_TO_BOHR

    blocks = None
    if esp:
        blocks = read_esp(esp)
        if scale != 1.0:
            fd, tmp = tempfile.mkstemp(prefix="ncaa_esp_", suffix=".esp")
            os.close(fd)
            write_esp(tmp, blocks, scale)
            replace_arg(argv, "-e", tmp)
            temps.append(tmp)

    if qin and not is_qout(qin):
        if blocks is None:
            raise SystemExit("py_resp shim: flat qin given without -e ESP file")
        nmol = read_nmol(inp)
        fd, tmp = tempfile.mkstemp(prefix="ncaa_qin_", suffix=".qin")
        os.close(fd)
        write_qout(tmp, parse_flat_qin(qin), blocks, nmol, coord_scale=scale)
        replace_arg(argv, "-q", tmp)
        temps.append(tmp)

    sym_sdf = os.environ.get("NCAA_SYM_SDF")
    if inp and sym_sdf and os.path.isfile(sym_sdf):
        sym_tmp = _inject_stage2_symmetry(inp, sym_sdf)
        if sym_tmp:
            replace_arg(argv, "-i", sym_tmp)
            temps.append(sym_tmp)

    real = real_py_resp()
    try:
        return subprocess.call([sys.executable, real] + argv)
    finally:
        for t in temps:
            try:
                os.unlink(t)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
