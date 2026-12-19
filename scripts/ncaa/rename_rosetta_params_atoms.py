#!/usr/bin/env python3
"""
Harmonize Rosetta polymer-.params atom names with the AMBER/PDB names used by
the ncaa_workflow (Wijesiri & Brown, Methods Enzymol. 2025).

Why this shim exists
--------------------
molfile_to_params_polymer.py --polymer assigns "greek-key" names with its own
graph-distance algorithm.  Those names are internally consistent but do not
match the PDB/AMBER names produced by the ncAA prototype and consumed by
tLeap.  Rosetta therefore writes PDBs whose atom names do not match the
LEaP templates, breaking the single-definition hand-off the paper is built on.

For any residue the mapping is derivable without hard-coding: the prototype
writes ``<TAG>.sdf`` with a ``<PDBAtomNames>`` property in atom order, and
molfile_to_params_polymer.py writes ``<TAG>_0001.pdb`` with the same
coordinates in params order.  Element-aware nearest-neighbour coordinate matching
gives params-name -> prototype-name; applying the same ``fix_amber_name`` rule
used by 5_resp.sh (leading digits move to the end: 1HB -> HB1, 1H2 -> H21) gives
the exact names that appear in the .prepin/.mol2 templates.

This script preserves Rosetta's fixed 4-character PDB atom-name field width in
ATOM records (columns 5-8) and renames all name-bearing fields (never the
Rosetta/MM type columns) across ATOM, BOND_TYPE, BOND, CHI, NBR_ATOM,
FIRST_SIDECHAIN_ATOM, LOWER_CONNECT, UPPER_CONNECT, CONNECT, ICOOR_INTERNAL,
LOOP, CUT_BOND, ACT_COORD_ATOMS, METAL_BINDING_ATOMS, RING_ATOMS,
FORMAL_CHARGE, ATOM_ALIAS, VIRTUAL_SHADOW, and single-line IMPROPER records.
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import sys


# ---------------------------------------------------------------------------
# Prototype SDF
# ---------------------------------------------------------------------------

def read_sdf_atoms_and_names(path: str):
    """Return (elements, coords, pdb_names) from a prototype SDF."""
    text = open(path, encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    if len(lines) < 5:
        raise ValueError(f"{path}: not an SDF")

    na = None
    atom_start = None
    for i in range(min(10, len(lines))):
        m = re.match(r"^\s*(\d+)\s+(\d+)", lines[i])
        if m:
            na = int(m.group(1))
            atom_start = i + 1
            break
    if na is None:
        raise ValueError(f"{path}: could not find V2000 counts line")

    elements, coords = [], []
    for i in range(atom_start, atom_start + na):
        line = lines[i]
        try:
            x = float(line[0:10])
            y = float(line[10:20])
            z = float(line[20:30])
        except ValueError:
            parts = line.split()
            x, y, z = map(float, parts[0:3])
        el = line[31:34].strip() if len(line) >= 34 else ""
        if not el:
            el = line.split()[3] if len(line.split()) > 3 else ""
        elements.append(el.upper())
        coords.append((x, y, z))

    m = re.search(r">\s*<PDBAtomNames>[^\n]*\n([^\n]+)", text)
    if not m:
        raise ValueError(
            f"{path}: no <PDBAtomNames> property. Regenerate the prototype "
            "with the current ncaa_generate_prototype.py."
        )
    names = [n.strip() for n in m.group(1).split(",")]
    if len(names) != na:
        raise ValueError(
            f"{path}: PDBAtomNames has {len(names)} entries but SDF has {na} atoms"
        )
    return elements, coords, names


# ---------------------------------------------------------------------------
# Rosetta-generated PDB
# ---------------------------------------------------------------------------

def _infer_element_from_pdb(line: str, name: str) -> str:
    """Read PDB element column (cols 77-78) or infer element from atom name."""
    if len(line) >= 78:
        el = line[76:78].strip()
        if el and el.isalpha():
            return el.upper()
    cleaned = re.sub(r"[^A-Za-z]", "", name)
    if not cleaned:
        return ""
    if cleaned[:2].upper() in ("CL", "BR", "SI", "SE", "MG", "ZN", "FE", "NA", "CA"):
        return cleaned[:2].upper()
    return cleaned[0].upper()


def read_pdb_atoms(path: str):
    """Return list of (pdb_name, element, (x, y, z)) for ATOM/HETATM records."""
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name = line[12:16].strip()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            parts = line.split()
            x, y, z = map(float, parts[6:9])
        el = _infer_element_from_pdb(line, name)
        rows.append((name, el, (x, y, z)))
    return rows


# ---------------------------------------------------------------------------
# Naming rule shared with 5_resp.sh
# ---------------------------------------------------------------------------

def fix_amber_name(name: str) -> str:
    """Move leading digits to the end (1HB -> HB1, 2H2 -> H22)."""
    m = re.match(r"^(\d+)(.+)$", name)
    return f"{m.group(2)}{m.group(1)}" if m else name


def format_params_atom_name(name: str) -> str:
    """Format a 1-4 char atom name into Rosetta's fixed 4-char PDB field."""
    if not name or len(name) > 4:
        raise ValueError(
            f"Rosetta/PDB atom name must be 1-4 characters, got '{name}' (len={len(name)})"
        )
    if len(name) == 4:
        return name
    return f" {name:<3s}"


def read_params_atom_names(path: str) -> list[str]:
    """Return ordered list of atom names from ATOM records in a Rosetta .params file."""
    names: list[str] = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("ATOM "):
            parts = line.split()
            if len(parts) >= 2:
                names.append(parts[1])
    return names


def derive_mapping(
    pdb_path: str,
    sdf_path: str,
    max_distance: float,
    params_path: str | None = None,
) -> dict[str, str]:
    """Derive params-name -> AMBER/PDB-name by element-aware coordinate matching.

    Note: Rosetta's `molfile_to_params_polymer.py` writes `<TAG>_0001.pdb` atoms in the
    exact same order as the `ATOM` records in `<TAG>.params`, but truncates 4-char names
    for 2-letter elements (e.g. `CLT1` in `.params` becomes ` CLT` in `_0001.pdb`).
    When `params_path` is provided, we resolve each PDB atom back to its exact untruncated
    name in `.params` so halogens (`Cl`, `Br`, `Se`, `Si`, etc.) never fail with
    'mapped names never appear in the params'.
    """
    elements, coords, pdb_names = read_sdf_atoms_and_names(sdf_path)
    pdb_atoms = read_pdb_atoms(pdb_path)
    if not pdb_atoms:
        raise ValueError(f"{pdb_path}: no ATOM/HETATM records")

    params_names: list[str] | None = None
    if params_path:
        cand = read_params_atom_names(params_path)
        if len(cand) == len(pdb_atoms) and all(
            pn == pa[0] or pn.startswith(pa[0]) for pn, pa in zip(cand, pdb_atoms)
        ):
            params_names = cand

    mapping: dict[str, str] = {}
    used: dict[int, str] = {}
    worst = 0.0
    for idx, (pdb_name, pdb_el, pc) in enumerate(pdb_atoms):
        src_name = params_names[idx] if params_names is not None else pdb_name
        best_j, best_d2 = None, float("inf")
        for j, (sc, s_el) in enumerate(zip(coords, elements)):
            if pdb_el and s_el and pdb_el != s_el:
                continue
            d2 = (
                (pc[0] - sc[0]) ** 2
                + (pc[1] - sc[1]) ** 2
                + (pc[2] - sc[2]) ** 2
            )
            if d2 < best_d2:
                best_d2, best_j = d2, j
        if best_j is None:
            raise ValueError(
                f"{src_name} (element {pdb_el}): no matching element in {sdf_path}"
            )
        d = math.sqrt(best_d2)
        worst = max(worst, d)
        if d > max_distance:
            raise ValueError(
                f"{src_name} (element {pdb_el}): nearest same-element SDF atom is "
                f"{d:.3f} A away (limit {max_distance:.3f} A). The PDB and SDF are "
                "probably not the same geometry; pass --map explicitly."
            )
        target = fix_amber_name(pdb_names[best_j])
        if len(target) > 4:
            raise ValueError(
                f"Target AMBER/PDB atom name '{target}' (for {src_name}) exceeds "
                "the 4-character PDB/Rosetta limit."
            )
        if best_j in used:
            raise ValueError(
                f"SDF atom {best_j + 1} ({pdb_names[best_j]}) matched by both "
                f"{used[best_j]} and {src_name}"
            )
        used[best_j] = src_name
        if src_name != target:
            mapping[src_name] = target

    print(
        f"Coordinate match: {len(pdb_atoms)} atoms, "
        f"worst distance {worst:.4f} A (element-verified)"
    )
    return mapping


# ---------------------------------------------------------------------------
# Params rewriting
# ---------------------------------------------------------------------------

def _rewrite_atom_line(line: str, ren) -> str:
    """Rewrite an ATOM record while strictly preserving columns 5-8 (4-char field)."""
    parts = line.split()
    if len(parts) < 2:
        return line
    old_name = parts[1]
    new_name = ren(old_name)
    formatted = format_params_atom_name(new_name)

    # Standard Rosetta params layout: "ATOM " + 4-char name + whitespace + rest.
    m = re.match(r"^(\s*ATOM )(.{4})(\s+\S.*)$", line)
    if m and m.group(2).strip() == old_name:
        return f"{m.group(1)}{formatted}{m.group(3)}"

    # Fallback if prior edits already shifted column spacing: rebuild with 4-char slot.
    m2 = re.match(r"^(\s*ATOM)\s+\S+(\s+.*)$", line)
    if m2:
        rest = m2.group(2)
        if not rest.startswith(" "):
            rest = " " + rest
        return f"{m2.group(1)} {formatted}{rest}"
    return line


def rewrite_params(path: str, mapping: dict[str, str], check_only: bool = False) -> None:
    for new in mapping.values():
        if not new or len(new) > 4:
            raise SystemExit(f"Invalid target atom name (must be 1-4 chars): '{new}'")

    counts = {old: 0 for old in mapping}

    def ren(tok: str) -> str:
        if tok in mapping:
            counts[tok] += 1
            return mapping[tok]
        return tok

    out_lines: list[str] = []

    for raw in open(path, encoding="utf-8", errors="replace"):
        line = raw.rstrip("\n")
        stripped = line.strip()

        if stripped.startswith("ATOM "):
            out_lines.append(_rewrite_atom_line(line, ren))
        elif stripped.startswith(("BOND_TYPE ", "BOND ")):
            p = stripped.split()
            if len(p) >= 3:
                p[1], p[2] = ren(p[1]), ren(p[2])
            out_lines.append(" ".join(p))
        elif stripped.startswith("CHI "):
            p = stripped.split()
            p[2:] = [ren(x) for x in p[2:]]
            out_lines.append(" ".join(p))
        elif stripped.startswith("PROTON_CHI "):
            out_lines.append(line)
        elif stripped.startswith((
            "NBR_ATOM ",
            "FIRST_SIDECHAIN_ATOM ",
            "LOWER_CONNECT ",
            "UPPER_CONNECT ",
            "CONNECT ",
        )):
            p = stripped.split()
            if len(p) >= 2:
                p[1] = ren(p[1])
            out_lines.append(" ".join(p))
        elif stripped.startswith("ICOOR_INTERNAL "):
            p = stripped.split()
            if len(p) >= 2:
                p[1] = ren(p[1])
            for j in (5, 6, 7):
                if j < len(p):
                    p[j] = ren(p[j])
            out_lines.append(" ".join(p))
        elif stripped.startswith((
            "LOOP ",
            "CUT_BOND ",
            "ACT_COORD_ATOMS ",
            "METAL_BINDING_ATOMS ",
            "RING_ATOMS ",
            "VIRTUAL_SHADOW ",
        )):
            p = stripped.split()
            p[1:] = [ren(x) for x in p[1:]]
            out_lines.append(" ".join(p))
        elif stripped.startswith("FORMAL_CHARGE "):
            p = stripped.split()
            if len(p) >= 3:
                p[1] = ren(p[1])
            out_lines.append(" ".join(p))
        elif stripped.startswith("ATOM_ALIAS "):
            p = stripped.split()
            if len(p) >= 2:
                p[1] = ren(p[1])
            out_lines.append(" ".join(p))
        elif stripped.startswith("IMPROPER "):
            # Single-line improper record if present (never consume subsequent lines).
            p = stripped.split()
            p[1:] = [x if x.startswith(("+M", "-M")) else ren(x) for x in p[1:]]
            out_lines.append(" ".join(p))
        else:
            out_lines.append(line)

    missing = [old for old, n in counts.items() if n == 0]
    if missing:
        raise SystemExit(
            "These mapped names never appear in the params: " + ", ".join(missing)
        )

    atom_names = [l.split()[1] for l in out_lines if l.startswith("ATOM ")]
    dupes = sorted({n for n in atom_names if atom_names.count(n) > 1})
    if dupes:
        raise SystemExit(f"Duplicate atom names after renaming: {dupes}")
    too_long = [n for n in atom_names if len(n) > 4]
    if too_long:
        raise SystemExit(f"Atom names exceeding 4 chars after renaming: {too_long}")

    print(
        "Replacements: "
        + ", ".join(f"{k}->{v} x{counts[k]}" for k, v in sorted(mapping.items()))
    )
    if check_only:
        print("Check only; no file written.")
        return
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out_lines) + "\n")
    print(f"Renamed {path}")


def main():
    ap = argparse.ArgumentParser(
        description="Rename Rosetta polymer params atom names to AMBER/PDB "
                    "names, deriving the mapping automatically when possible."
    )
    ap.add_argument("params")
    ap.add_argument(
        "--map", nargs="+", default=[], metavar="OLD=NEW",
        help="manual Rosetta name = AMBER/PDB name mappings",
    )
    ap.add_argument(
        "--from-pdb", default=None,
        help="<TAG>_0001.pdb written by molfile_to_params_polymer.py",
    )
    ap.add_argument(
        "--from-sdf", default=None,
        help="<TAG>.sdf written by ncaa_generate_prototype.py",
    )
    ap.add_argument(
        "--max-distance", type=float, default=0.05,
        help="maximum PDB/SDF coordinate mismatch in Angstrom",
    )
    ap.add_argument(
        "--backup", default=None,
        help="write the original params here before renaming",
    )
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    mapping: dict[str, str] = {}
    if args.from_pdb or args.from_sdf:
        if not (args.from_pdb and args.from_sdf):
            ap.error("--from-pdb and --from-sdf must be given together")
        mapping.update(
            derive_mapping(args.from_pdb, args.from_sdf, args.max_distance, params_path=args.params)
        )

    for item in args.map:
        if "=" not in item:
            ap.error(f"bad --map entry (need OLD=NEW): {item}")
        old, new = (s.strip() for s in item.split("=", 1))
        if old and new and old != new:
            mapping[old] = new

    if not mapping:
        print("Nothing to rename (all names already match).")
        return
    targets = list(mapping.values())
    if len(set(targets)) != len(targets):
        ap.error("duplicate target names in mapping")

    if args.backup and not args.check_only:
        shutil.copyfile(args.params, args.backup)
    rewrite_params(args.params, mapping, check_only=args.check_only)


if __name__ == "__main__":
    main()
