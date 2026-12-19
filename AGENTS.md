# AGENTS.md — Non-Negotiable Scientific & Engineering Rules for `Rosetta-ncAA-MD-Streamlit`

## 1. Chemical Structure Integrity (Absolute Rule)
> **A drug macrocycle's structure must never be modified or truncated; if any part cannot be parameterized/built yet, the pipeline must block and explain why, never simulate a different molecule.**

- Never strip, omit, or substitute any residue, crosslink, click-chemistry linker, stereocenter, or functional group to silence a downstream error.
- Every residue/linker/block in a user-provided peptide or macrocycle must be accounted for with exact atom-for-atom, stereocenter-for-stereocenter fidelity across Steps 1–5.
- If any detected residue or covalent block lacks validated Rosetta (`.params`) and AMBER (`_amber.prepin` + `_amber.frcmod`) parameters, Steps 2–5 **must fail closed** with a clear diagnostic telling the user which monomer(s) still require parameterization.

## 2. Generality (Zero Residue Hardcoding)
- All parsing, preflight, parameterization, docking, FlexPepDock, OpenMM MD, and notebooks must remain 100% general for arbitrary non-canonical α-amino acids (`L` and `D`), multi-ncAA sequences, and non-α backbone linkers (such as CuAAC click-triazole ω-amino-acid linkers, β/γ-amino acids, and peptidomimetic scaffolds).

## 3. One-Time QM + Multi-Conformer RESP Discipline (Wijesiri & Brown, *Methods Enzymol.* 2025)
- Always cap free monomers/linkers with standardized **Acetyl (`ACE`)** + **N-Methylamide (`NME`)** caps before MM minimization, conformer sampling, Psi4 QM optimization/ESP, and cap-constrained multi-conformer **PyRESP**.
- Strip `ACE`/`NME` caps only afterward when generating polymer Rosetta `.params` and AMBER `_amber.prepin`.
- Never substitute non-QM or AM1-BCC charge shortcuts in Step 1 or Step 5.
- Never overwrite canonical AMBER `ff14SB` (`parm10.dat`) parameters in `_amber.frcmod`.
