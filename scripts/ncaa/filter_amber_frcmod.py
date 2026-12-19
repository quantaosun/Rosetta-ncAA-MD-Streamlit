#!/usr/bin/env python3
"""
Regenerate and filter an AMBER `<TAG>_amber.frcmod` so it NEVER overwrites
canonical `ff14SB` protein parameters in `tleap`.

Why this exists
---------------
Calling `parmchk2 -i <TAG>_amber.prepin -f prepi -o <TAG>_amber.frcmod` without
`-p <parm10.dat>` treats uppercase AMBER protein types (`N`, `H`, `CT`, `C`,
`O`, `CA`, etc.) as unknown to GAFF and writes GAFF-derived MASS/BOND/ANGLE/
DIHE/NONBON blocks into `*_amber.frcmod`. Loading that frcmod after
`source leaprc.protein.ff14SB` silently corrupts canonical protein residues in
the resulting `prmtop` with zero `tleap` warnings.

This script:
  1. Locates AmberTools' `parm10.dat` and `frcmod.ff14SB`.
  2. Re-runs `parmchk2 -i <prepin> -f prepi -o <frcmod> -p <parm10.dat>`.
  3. Strips any remaining MASS/BOND/ANGLE/DIHE/NONBON entries whose atom-type
     tuple is already defined in `parm10.dat` or `frcmod.ff14SB`.
  4. Reports any `ATTN, need revision` lines so validation can flag missing
     force-field parameters explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SECTIONS = ("MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON")


def find_amber_parm_dir() -> Path | None:
    candidates: list[Path] = []
    if os.environ.get("AMBERHOME"):
        candidates.append(Path(os.environ["AMBERHOME"]) / "dat" / "leap" / "parm")
    for tool in ("parmchk2", "tleap"):
        w = shutil.which(tool)
        if w:
            candidates.append(Path(w).resolve().parents[1] / "dat" / "leap" / "parm")
    candidates.append(Path(sys.executable).resolve().parents[1] / "dat" / "leap" / "parm")
    for p in candidates:
        if (p / "parm10.dat").is_file():
            return p
    return None


def _norm_key(section: str, line: str) -> tuple[str, ...] | None:
    s = line.strip()
    if not s:
        return None
    if section in ("MASS", "NONBON"):
        tok = s.split()[0]
        return (tok,)
    if section == "BOND":
        m = re.match(r"^([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})\s", line)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            return tuple(sorted((a, b)))
    elif section == "ANGLE":
        m = re.match(r"^([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})\s", line)
        if m:
            a, b, c = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            return (a, b, c) if a <= c else (c, b, a)
    elif section == "DIHE":
        m = re.match(
            r"^([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})\s",
            line,
        )
        if m:
            t = tuple(g.strip() for g in m.groups())
            return min(t, t[::-1])
    elif section == "IMPROPER":
        m = re.match(
            r"^([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})-([A-Za-z0-9*+ ]{2})\s",
            line,
        )
        if m:
            return tuple(g.strip() for g in m.groups())
    return None


def _load_canonical_keys(parm_dir: Path) -> dict[str, set[tuple[str, ...]]]:
    keys: dict[str, set[tuple[str, ...]]] = {s: set() for s in SECTIONS}

    # Parse frcmod.ff14SB (standard section headers) and parm10.dat (blank-line separated blocks).
    ff14 = parm_dir / "frcmod.ff14SB"
    if ff14.is_file():
        sec = None
        for line in ff14.read_text(encoding="utf-8", errors="replace").splitlines():
            st = line.strip()
            if st in SECTIONS:
                sec = st
                continue
            if sec and st:
                k = _norm_key(sec, line)
                if k:
                    keys[sec].add(k)

    parm10 = parm_dir / "parm10.dat"
    if parm10.is_file():
        lines = parm10.read_text(encoding="utf-8", errors="replace").splitlines()
        # parm10.dat block order: title, MASS, hydrophilicity, BOND, ANGLE, DIHE, IMPROPER, HBOND, EQUIV, MOD4(NONBON)
        in_mod4 = False
        for line in lines[1:]:
            st = line.strip()
            if st.startswith("MOD4"):
                in_mod4 = True
                continue
            if st == "END":
                in_mod4 = False
                continue
            if in_mod4 and st:
                k = _norm_key("NONBON", line)
                if k:
                    keys["NONBON"].add(k)
                continue
            for sec in ("DIHE", "ANGLE", "BOND"):
                k = _norm_key(sec, line)
                if k:
                    keys[sec].add(k)
                    break
            else:
                # MASS lines in parm10.dat: "N  14.01         0.530 ..."
                m = re.match(r"^([A-Z0-9*+]{1,2})\s+\d+\.\d+\s+", line)
                if m:
                    keys["MASS"].add((m.group(1),))
    return keys


def filter_frcmod_file(
    frcmod_path: Path,
    canonical_keys: dict[str, set[tuple[str, ...]]],
) -> dict:
    """Remove canonical ff14SB overrides from an amber frcmod file in place."""
    lines = frcmod_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    sec: str | None = None
    removed: list[str] = []
    attn_lines: list[str] = []

    for line in lines:
        st = line.strip()
        if st in SECTIONS:
            sec = st
            out.append(line)
            continue
        if sec and st:
            if "ATTN" in st:
                attn_lines.append(st)
            k = _norm_key(sec, line)
            if k is not None and k in canonical_keys.get(sec, set()):
                removed.append(f"{sec}: {st}")
                continue
        out.append(line)

    frcmod_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return {
        "removed_canonical_overrides": len(removed),
        "removed_examples": removed[:10],
        "attn_lines": attn_lines,
    }


def regenerate_and_filter(prepin_path: Path | str, frcmod_path: Path | str) -> dict:
    prepin_path = Path(prepin_path)
    frcmod_path = Path(frcmod_path)
    parm_dir = find_amber_parm_dir()
    if parm_dir is None:
        raise FileNotFoundError(
            "Could not locate AmberTools dat/leap/parm/parm10.dat; set AMBERHOME."
        )
    parm10 = parm_dir / "parm10.dat"
    parmchk2 = shutil.which("parmchk2") or str(Path(sys.executable).with_name("parmchk2"))
    if not Path(parmchk2).exists():
        raise FileNotFoundError(f"parmchk2 not found: {parmchk2}")

    proc = subprocess.run(
        [parmchk2, "-i", str(prepin_path), "-f", "prepi", "-o", str(frcmod_path), "-p", str(parm10)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"parmchk2 failed:\n{proc.stdout}\n{proc.stderr}")

    canonical = _load_canonical_keys(parm_dir)
    info = filter_frcmod_file(frcmod_path, canonical)
    info["parm10"] = str(parm10)
    info["frcmod"] = str(frcmod_path)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prepin")
    ap.add_argument("frcmod")
    args = ap.parse_args(argv)
    info = regenerate_and_filter(args.prepin, args.frcmod)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
