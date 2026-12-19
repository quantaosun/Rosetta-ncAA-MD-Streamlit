#!/usr/bin/env python3
"""Copy RESP charges from an AMBER prepin into a Rosetta polymer .params.

The paper's prototype step lets ``molfile_to_params_polymer.py`` assign
partial charges (Rosetta/ref2015 scale).  When shared Rosetta/AMBER
electrostatics are explicitly requested, this helper copies the prepin RESP
charges into the ``ATOM`` charge column by atom name.

Hard guarantees enforced by this script (exits non-zero on violation):
  * Exact bidirectional atom-name set equality between .params and .prepin
    (excluding only prepgen DUMM frame atoms).
  * Prepin total charge within 0.01 e of the expected integer net charge.
  * 3-decimal rounding residual is redistributed deterministically so the
    final .params partial charges sum to the exact integer net charge (0.000).
  * Original column padding of every ATOM record is preserved.

Usage:
    python sync_params_charges.py RESIDUE.params RESIDUE_amber.prepin \
        [--target-charge 0] [--out RESIDUE.params] [--decimals 3]
"""

from __future__ import annotations

import argparse
import re
import sys


def read_prepin_charges(path: str) -> tuple[dict[str, float], float]:
    """Return ({atom_name: charge}, total_charge) from an Amber prepin."""
    names: dict[str, float] = {}
    total = 0.0
    seen_atoms = False
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        parts = line.split()
        if len(parts) >= 10 and parts[0].isdigit():
            try:
                q = float(parts[-1])
            except ValueError:
                continue
            name = parts[1]
            if name.upper().startswith("DUMM"):
                continue
            if name in names:
                raise SystemExit(f"duplicate atom name '{name}' in prepin {path}")
            names[name] = q
            total += q
            seen_atoms = True
        elif seen_atoms and parts and not parts[0].isdigit():
            break
    if not names:
        raise SystemExit(f"no atom records found in prepin {path}")
    return names, total


def balance_rounded_charges(
    charges: dict[str, float],
    target_charge: int,
    decimals: int = 3,
) -> dict[str, float]:
    """Round charges to `decimals` places and distribute rounding drift so
    the sum equals `target_charge` exactly."""
    scale = 10 ** decimals
    target_units = int(round(target_charge * scale))

    # Track (rounding_error, atom_name) to adjust atoms closest to the half-step.
    rounded_units: dict[str, int] = {}
    remainders: dict[str, float] = {}
    for name, q in charges.items():
        exact_u = q * scale
        u = int(round(exact_u))
        rounded_units[name] = u
        remainders[name] = exact_u - u  # positive => rounded down; negative => rounded up

    diff = target_units - sum(rounded_units.values())
    if diff != 0:
        # Prefer heavy atoms (not starting with H) when distributing 0.001 e ticks;
        # fall back to all atoms if needed.
        heavy = [n for n in charges if not n.upper().startswith("H")]
        pool = heavy if len(heavy) >= abs(diff) else list(charges.keys())
        step = 1 if diff > 0 else -1
        # Sort so atoms most rounded down get +1, or most rounded up get -1.
        order = sorted(
            pool,
            key=lambda n: (-remainders[n] if step > 0 else remainders[n], n),
        )
        for i in range(abs(diff)):
            chosen = order[i % len(order)]
            rounded_units[chosen] += step

    balanced = {name: rounded_units[name] / scale for name in charges}
    final_sum = sum(balanced.values())
    if abs(final_sum - target_charge) > 10 ** (-(decimals + 2)):
        raise RuntimeError(
            f"Charge balancing failed: sum={final_sum:.6f}, target={target_charge}"
        )
    return balanced


def sync_text(
    params_text: str,
    charges: dict[str, float],
    target_charge: int | None = None,
    decimals: int = 3,
) -> tuple[str, dict]:
    """Return (new_text, report) with ATOM charge columns replaced and balanced."""
    params_atoms = [
        line.split()[1]
        for line in params_text.splitlines()
        if line.startswith("ATOM ") and len(line.split()) >= 5
    ]
    if not params_atoms:
        raise ValueError("No ATOM records found in params file")

    params_set = set(params_atoms)
    prepin_set = set(charges.keys())
    missing_in_params = sorted(prepin_set - params_set)
    missing_in_prepin = sorted(params_set - prepin_set)

    prepin_sum = sum(charges.values())
    target = int(round(prepin_sum)) if target_charge is None else int(target_charge)
    balanced = (
        balance_rounded_charges(charges, target, decimals=decimals)
        if not missing_in_params and not missing_in_prepin
        else {k: round(v, decimals) for k, v in charges.items()}
    )

    out: list[str] = []
    seen: set[str] = set()
    changed = 0
    max_delta = 0.0
    final_sum = 0.0
    # Preserve every byte of original ATOM padding; replace only the trailing charge token.
    tail_re = re.compile(r"^(.*?)(\s+)(\S+)(\s*)$")
    for line in params_text.splitlines():
        if line.startswith("ATOM "):
            parts = line.split()
            if len(parts) >= 5 and parts[1] in balanced:
                name = parts[1]
                old = float(parts[-1])
                new = balanced[name]
                max_delta = max(max_delta, abs(new - old))
                m = tail_re.match(line)
                if m:
                    head, sep, token, trail = m.groups()
                    text = f"{new:.{decimals}f}"
                    if len(text) < len(token):
                        text = text.rjust(len(token))
                    line = head + sep + text + trail
                    seen.add(name)
                    changed += 1
                    final_sum += new
        out.append(line)

    report = {
        "params_atoms": len(params_atoms),
        "copied_atoms": len(seen),
        "changed": changed,
        "max_abs_delta": round(max_delta, 6),
        "prepin_charge_sum": round(prepin_sum, 6),
        "params_charge_sum": round(final_sum, 6),
        "target_charge": target,
        "missing_in_params": missing_in_params,
        "missing_in_prepin": missing_in_prepin,
    }
    return "\n".join(out) + "\n", report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("params")
    ap.add_argument("prepin")
    ap.add_argument(
        "--target-charge", type=int, default=None,
        help="expected integer net charge (default: round(prepin sum))",
    )
    ap.add_argument("--decimals", type=int, default=3)
    ap.add_argument(
        "--out", default=None,
        help="output params (default: overwrite input)",
    )
    ap.add_argument(
        "--check", action="store_true",
        help="report only; do not write",
    )
    args = ap.parse_args()

    charges, total = read_prepin_charges(args.prepin)
    target = int(round(total)) if args.target_charge is None else args.target_charge
    if abs(total - target) > 0.01:
        raise SystemExit(
            f"ERROR: prepin charge sum ({total:+.6f}) deviates from target "
            f"integer charge ({target:+d}) by more than 0.01 e"
        )

    text = open(args.params, "r", encoding="utf-8", errors="replace").read()
    new_text, report = sync_text(
        text, charges, target_charge=target, decimals=args.decimals
    )
    print(f"prepin charge sum: {total:+.6f} (target {target:+d})")
    print(f"atom names copied: {report['copied_atoms']}/{report['params_atoms']}")
    print(f"params charge sum (balanced): {report['params_charge_sum']:+.{args.decimals}f}")
    print(f"max |old - new| charge: {report['max_abs_delta']:.4f}")

    errors = []
    if report["missing_in_params"]:
        errors.append(
            "prepin atoms missing from params: " + ", ".join(report["missing_in_params"])
        )
    if report["missing_in_prepin"]:
        errors.append(
            "params atoms missing from prepin: " + ", ".join(report["missing_in_prepin"])
        )
    if abs(report["params_charge_sum"] - target) > 1e-4:
        errors.append(
            f"params charge sum ({report['params_charge_sum']:+.6f}) != target ({target:+d})"
        )
    if errors:
        raise SystemExit("ERROR: " + "; ".join(errors))

    if args.check:
        return 0
    out = args.out or args.params
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(new_text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
