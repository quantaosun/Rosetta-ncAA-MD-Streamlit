#!/usr/bin/env python3
"""
Residue-agnostic chemical-typing and property auditor/patcher for Rosetta
polymer `.params` files.

Cross-checks a generated `.params` file against the prototype SDF using RDKit
chemical perception (no residue hardcoding, no canonical-parent assumptions):

  1. Aromatic ring bond orders: upgrades Kekule `1`/`2` BOND_TYPE records
     between aromatic atoms to Rosetta aromatic bond order (`4`), while
     preserving Rosetta's canonical `CH0` (substituted) vs `aroC` (protonated)
     aromatic carbon typing convention.
  2. Ether oxygen typing: flags/fixes sp3 2-coordinate ether oxygens (`C-O-C`,
     non-ester) that `molfile_to_params_polymer.py` mistyped as hydroxyl `OH`
     -> `Oet3`.
  3. Rosetta `PROPERTIES`: verifies/repairs `AROMATIC`, `ALIPHATIC`, `POLAR`,
     `CHARGED`, `SIDECHAIN_THIOL`, and `L_AA`/`D_AA` chirality properties.
  4. In-ring `CHI` check: detects any CHI record whose central bond (`a2-a3`)
     lies inside a ring (invalid torsion for Rosetta packing).
  5. Backbone `ICOOR_INTERNAL` geometry check (`N-CA-C` angle & `CB` torsion
     chirality sign) via `preflight.check_params_backbone_icoor`.
  6. Atom-name length (<= 4), uniqueness, and integer net charge checks.

Usage:
  python scripts/ncaa/audit_params_chemistry.py RES.params RES.sdf [--fix] \
      [--expected-chirality L] [--expected-charge 0]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import preflight  # noqa: E402
from rename_rosetta_params_atoms import fix_amber_name  # noqa: E402
from sync_params_charges import balance_rounded_charges  # noqa: E402


def _load_sdf_with_names(sdf_path: Path) -> tuple[Chem.Mol, dict[str, int]]:
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False)
    if mol is None:
        raise ValueError(f"Could not parse SDF: {sdf_path}")
    text = sdf_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r">\s*<PDBAtomNames>[^\n]*\n([^\n]+)", text)
    if not m:
        raise ValueError(f"{sdf_path}: missing <PDBAtomNames> property")
    raw_names = [n.strip() for n in m.group(1).split(",")]
    if len(raw_names) != mol.GetNumAtoms():
        raise ValueError(
            f"{sdf_path}: {len(raw_names)} PDBAtomNames vs {mol.GetNumAtoms()} SDF atoms"
        )
    name_to_idx: dict[str, int] = {}
    for i, raw in enumerate(raw_names):
        amber_name = fix_amber_name(raw)
        name_to_idx[amber_name] = i
        if raw not in name_to_idx:
            name_to_idx[raw] = i
    return mol, name_to_idx


def _is_ether_oxygen(mol: Chem.Mol, idx: int) -> bool:
    """True for sp3 2-coordinate C-O-C ether oxygen (excluding esters/anhydrides)."""
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetAtomicNum() != 8 or atom.GetDegree() != 2:
        return False
    nbrs = list(atom.GetNeighbors())
    if not all(n.GetAtomicNum() == 6 for n in nbrs):
        return False
    for c in nbrs:
        for b in c.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c).GetAtomicNum() == 8:
                return False
    return True


def _extract_residue_sidechain_indices(
    mol: Chem.Mol,
    params_atom_names: set[str],
    name_to_idx: dict[str, int],
) -> set[int]:
    bb_names = {"N", "CA", "C", "O", "H", "HA"}
    return {
        name_to_idx[n]
        for n in params_atom_names
        if n not in bb_names and n in name_to_idx
    }


def _expected_properties(
    mol: Chem.Mol,
    sc_indices: set[int],
    expected_charge: int,
    expected_chirality: str | None,
) -> list[str]:
    props = ["PROTEIN", "POLYMER", "ALPHA_AA"]
    if expected_chirality == "L":
        props.append("L_AA")
    elif expected_chirality == "D":
        props.append("D_AA")

    if expected_charge != 0:
        props.append("CHARGED")

    sc_heavy = [i for i in sc_indices if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    ri = mol.GetRingInfo()
    sc_rings = [r for r in ri.AtomRings() if any(i in sc_heavy for i in r)]
    has_aromatic = any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in sc_heavy)
    sc_elements = {mol.GetAtomWithIdx(i).GetSymbol() for i in sc_heavy}
    has_polar = bool(sc_elements & {"N", "O", "S", "P"})
    has_thiol = any(
        mol.GetAtomWithIdx(i).GetSymbol() == "S"
        and any(nbr.GetAtomicNum() == 1 for nbr in mol.GetAtomWithIdx(i).GetNeighbors())
        for i in sc_heavy
    )

    if has_aromatic:
        props.append("AROMATIC")
    elif not sc_rings:
        props.append("ALIPHATIC")

    if has_polar and expected_charge == 0:
        props.append("POLAR")
    if has_thiol:
        props.append("SIDECHAIN_THIOL")
    return props


def audit_and_fix_params(
    params_path: Path | str,
    sdf_path: Path | str,
    expected_chirality: str | None = None,
    expected_charge: int = 0,
    apply_fixes: bool = False,
) -> dict[str, Any]:
    """Audit a Rosetta polymer .params against its prototype SDF; optionally fix."""
    params_path = Path(params_path)
    sdf_path = Path(sdf_path)
    mol, name_to_idx = _load_sdf_with_names(sdf_path)

    lines = params_path.read_text(encoding="utf-8", errors="replace").splitlines()
    params_atom_names: list[str] = []
    charges: list[float] = []
    atom_rosetta_types: dict[str, str] = {}

    for line in lines:
        if line.startswith("ATOM "):
            p = line.split()
            if len(p) >= 5:
                params_atom_names.append(p[1])
                atom_rosetta_types[p[1]] = p[2]
                try:
                    charges.append(float(p[-1]))
                except ValueError:
                    pass

    params_set = set(params_atom_names)
    sc_indices = _extract_residue_sidechain_indices(mol, params_set, name_to_idx)
    desired_props = _expected_properties(mol, sc_indices, expected_charge, expected_chirality)

    # Identify aromatic bonds & ether oxygens in the residue.
    aromatic_pairs: set[frozenset[str]] = set()
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            u_names = [n for n in params_set if name_to_idx.get(n) == u]
            v_names = [n for n in params_set if name_to_idx.get(n) == v]
            for un in u_names:
                for vn in v_names:
                    aromatic_pairs.add(frozenset((un, vn)))

    ether_oxygens = {
        n for n in params_set
        if n in name_to_idx and _is_ether_oxygen(mol, name_to_idx[n])
    }

    findings: list[str] = []
    fixes_applied: list[str] = []
    in_ring_chis: list[str] = []
    out_lines: list[str] = []

    for line in lines:
        stripped = line.strip()

        # 1. Ether oxygen mistyped as hydroxyl OH -> Oet3.
        if stripped.startswith("ATOM "):
            p = stripped.split()
            if len(p) >= 5 and p[1] in ether_oxygens and p[2] == "OH":
                findings.append(
                    f"Ether oxygen '{p[1]}' has Rosetta type 'OH' (hydroxyl); expected 'Oet3'."
                )
                if apply_fixes:
                    # Replace first occurrence of ' OH ' after the 4-char atom name field.
                    prefix = line[:9]
                    rest = line[9:]
                    new_rest = re.sub(r"(\s+)OH(\s+)", r"\1Oet3\2", rest, count=1)
                    if new_rest == rest:
                        new_rest = re.sub(r"(\s+)OH(\s+)", r"\1Oet3 ", rest, count=1)
                    line = prefix + new_rest
                    fixes_applied.append(f"ATOM {p[1]}: OH -> Oet3")
            out_lines.append(line)
            continue

        # 2. Aromatic ring BOND_TYPE written as Kekule 1/2 -> Rosetta aromatic bond 4.
        if stripped.startswith("BOND_TYPE "):
            p = stripped.split()
            if len(p) >= 4 and frozenset((p[1], p[2])) in aromatic_pairs and p[3] not in ("4", "ARO"):
                findings.append(
                    f"Aromatic bond {p[1]}-{p[2]} uses Kekule order '{p[3]}'; expected '4'."
                )
                if apply_fixes:
                    p[3] = "4"
                    line = " ".join(p)
                    fixes_applied.append(f"BOND_TYPE {p[1]} {p[2]}: -> 4")
            out_lines.append(line)
            continue

        # 3. PROPERTIES check/update.
        if stripped.startswith("PROPERTIES "):
            cur_props = stripped.split()[1:]
            missing_p = [pr for pr in desired_props if pr not in cur_props]
            wrong_aliph = ("AROMATIC" in desired_props and "ALIPHATIC" in cur_props)
            wrong_chir = (
                (expected_chirality == "L" and "D_AA" in cur_props)
                or (expected_chirality == "D" and "L_AA" in cur_props)
            )
            if missing_p or wrong_aliph or wrong_chir:
                findings.append(
                    f"PROPERTIES mismatch: current={cur_props}, expected={desired_props}"
                )
                if apply_fixes:
                    # Preserve any extra custom Rosetta properties not conflicting with desired.
                    cleaned = [
                        pr for pr in cur_props
                        if not (wrong_aliph and pr == "ALIPHATIC")
                        and not (expected_chirality == "L" and pr == "D_AA")
                        and not (expected_chirality == "D" and pr == "L_AA")
                    ]
                    for pr in desired_props:
                        if pr not in cleaned:
                            cleaned.append(pr)
                    line = "PROPERTIES " + " ".join(cleaned)
                    fixes_applied.append("PROPERTIES updated")
            out_lines.append(line)
            continue

        # 4. In-ring CHI check (central bond a2-a3 must not be inside a ring).
        if stripped.startswith("CHI "):
            p = stripped.split()
            if len(p) >= 6:
                a2, a3 = p[3], p[4]
                if a2 in name_to_idx and a3 in name_to_idx:
                    b = mol.GetBondBetweenAtoms(name_to_idx[a2], name_to_idx[a3])
                    if b is not None and b.IsInRing():
                        in_ring_chis.append(stripped)
                        findings.append(f"CHI central bond {a2}-{a3} lies inside a ring: {stripped}")
            out_lines.append(line)
            continue

        out_lines.append(line)

    # 5. Duplicates, length, net charge, backbone ICOOR.
    dupes = sorted({n for n in params_atom_names if params_atom_names.count(n) > 1})
    too_long = sorted({n for n in params_atom_names if len(n) > 4})
    q_sum = round(sum(charges), 6)
    if dupes:
        findings.append(f"Duplicate atom names in params: {dupes}")
    if too_long:
        findings.append(f"Atom names exceeding 4 chars: {too_long}")
    charge_rebalanced = False
    if abs(q_sum - expected_charge) > 1e-3:
        if apply_fixes and abs(q_sum - expected_charge) <= 0.05 and len(params_atom_names) == len(charges):
            # Small rounding drift from molfile_to_params_polymer.py -> rebalance cleanly to exact integer.
            raw_map = dict(zip(params_atom_names, charges))
            bal_map = balance_rounded_charges(raw_map, expected_charge, decimals=3)
            tail_re = re.compile(r"^(.*?)(\s+)(\S+)(\s*)$")
            rebal_lines = []
            for ln in out_lines:
                if ln.startswith("ATOM "):
                    p = ln.split()
                    if len(p) >= 5 and p[1] in bal_map:
                        m = tail_re.match(ln)
                        if m:
                            head, sep, tok, trail = m.groups()
                            t = f"{bal_map[p[1]]:.3f}"
                            if len(t) < len(tok):
                                t = t.rjust(len(tok))
                            ln = head + sep + t + trail
                rebal_lines.append(ln)
            out_lines = rebal_lines
            q_sum = round(sum(bal_map.values()), 6)
            charge_rebalanced = True
            fixes_applied.append(f"Balanced rounding drift -> exact {expected_charge:+d}.000")
        else:
            findings.append(
                f"Params net charge ({q_sum:+.6f}) deviates from expected ({expected_charge:+d})"
            )

    icoor = preflight.check_params_backbone_icoor(
        params_path, expected_chirality=expected_chirality
    )
    findings.extend(icoor["issues"])

    if apply_fixes and fixes_applied:
        params_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    # Remaining unresolved findings if --fix was applied.
    unresolved = [
        f for f in findings
        if not (
            apply_fixes
            and (
                f.startswith("Ether oxygen ")
                or f.startswith("Aromatic bond ")
                or f.startswith("PROPERTIES mismatch:")
            )
        )
    ]

    return {
        "ok": len(unresolved) == 0,
        "params": str(params_path),
        "natoms": len(params_atom_names),
        "charge_sum": q_sum,
        "expected_properties": desired_props,
        "icoor": icoor,
        "in_ring_chis": in_ring_chis,
        "findings": findings,
        "fixes_applied": fixes_applied,
        "unresolved": unresolved,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit/fix Rosetta polymer .params chemistry.")
    ap.add_argument("params")
    ap.add_argument("sdf")
    ap.add_argument("--expected-chirality", choices=["L", "D"], default=None)
    ap.add_argument("--expected-charge", type=int, default=0)
    ap.add_argument("--fix", action="store_true", help="apply safe in-place fixes")
    args = ap.parse_args(argv)

    rep = audit_and_fix_params(
        args.params,
        args.sdf,
        expected_chirality=args.expected_chirality,
        expected_charge=args.expected_charge,
        apply_fixes=args.fix,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
