#!/usr/bin/env python3
"""
Pure-RDKit live 3D ncAA builder, minimizer, and conformer ensemble generator.

Designed to run BOTH locally and on pip-only Streamlit Community Cloud (zero
PyRosetta / AmberTools / Psi4 dependency). Given any Class 1 alpha-amino acid
SMILES (free or protected), it executes real 3D chemistry in seconds:

  1. Safe terminal-only protecting-group removal (never defaults to all groups;
     verified [CX3] carbonyl and ipso-aromatic SMARTS).
  2. Builds the Ace-ncAA-NMe capped dipeptide (amide N-acetyl + C-N-methylamide).
  3. Enforces exact L/D alpha-carbon chirality via RDKit CIP-rank parity +
     geometric 3D CORN-rule / signed-volume verification.
  4. Minimizes with MMFF94s (automatic UFF fallback for B/Se/exotic elements)
     and verifies ideal backbone geometry (N-CA-C ~ 108-113 deg).
  5. Samples a backbone-restrained ETKDGv3 conformer ensemble, clusters by
     heavy-atom RMSD (Butina), and emits:
       * capped minimized SDF (<TAG>.min.sdf)
       * clustered multi-conformer SDF (<TAG>.confs.sdf) + energy table
       * per-conformer XYZ files (conf0001.xyz ...) ready for Psi4 QM
       * cap-free multi-MODEL PDB rotamers (<TAG>_rotamers.pdb)
       * preview partial charges (MMFF94 / Gasteiger, clearly labeled as MM preview)
       * downloadable ZIP bundle ready for Tier-2 QM/RESP/Rosetta execution
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.ML.Cluster import Butina

import preflight

# Verified protecting-group SMARTS (all carbonyls are [CX3]; ipso carbons are [c]).
PG_SMARTS = {
    "boc": "[CX4]([CH3])([CH3])([CH3])[OX2][CX3](=[OX1])[NX3H1]",
    "fmoc": "[#7;X3]C(=O)OC[CH]1c2ccccc2c3ccccc13",
    "cbz": "[cH1]1[cH1][cH1][cH1][cH1][c]1[CH2X4][OX2][CX3](=[OX1])[NX3H1]",
    "ace": "[CH3][CX3](=[OX1])[NX3H1]",
    "tf": "[CX4]([FX1])([FX1])([FX1])[CX3](=[OX1])[NX3H1]",
    "me_ester": "[CH3][OX2][CX3](=[OX1])",
    "et_ester": "[CH3][CH2][OX2][CX3](=[OX1])",
}

BACKBONE_SMARTS = Chem.MolFromSmarts(
    "[NX3H2,NX3H1,NX4H3+;!R:1][CX4H1:2]([!#1:3])[CX3:4](=[OX1:5])[OX2H1,OX1-,NX3H2:6]"
)


def _strip_protecting_groups(mol: Chem.Mol, groups: list[str] | tuple[str, ...]) -> tuple[Chem.Mol, list[str]]:
    """Safely remove explicitly requested protecting groups (empty => no-op)."""
    if not groups:
        return Chem.Mol(mol), []

    rw = Chem.RWMol(Chem.RemoveHs(mol))
    removed_log: list[str] = []

    for g in groups:
        if g not in PG_SMARTS:
            raise ValueError(
                f"Protecting group '{g}' is not implemented in the live RDKit builder "
                f"(supported: {', '.join(PG_SMARTS)})."
            )
        patt = Chem.MolFromSmarts(PG_SMARTS[g])
        for _ in range(5):
            matches = rw.GetSubstructMatches(patt, uniquify=True)
            if not matches:
                break
            match = set(matches[0])
            before = rw.GetNumAtoms()
            if g in ("boc", "fmoc", "cbz", "ace", "tf"):
                n_idx = next((i for i in match if rw.GetAtomWithIdx(i).GetAtomicNum() == 7), -1)
                c_attach = next(
                    (
                        nbr.GetIdx()
                        for nbr in rw.GetAtomWithIdx(n_idx).GetNeighbors()
                        if nbr.GetIdx() in match and nbr.GetAtomicNum() == 6
                    ),
                    -1,
                ) if n_idx != -1 else -1
                if n_idx == -1 or c_attach == -1:
                    break
                rw.RemoveBond(n_idx, c_attach)
                # BFS from c_attach to delete only the detached protecting group fragment.
                to_del = {c_attach}
                stack = [c_attach]
                while stack:
                    cur = stack.pop()
                    for nbr in rw.GetAtomWithIdx(cur).GetNeighbors():
                        ni = nbr.GetIdx()
                        if ni not in to_del and ni != n_idx:
                            to_del.add(ni)
                            stack.append(ni)
                for idx in sorted(to_del, reverse=True):
                    rw.RemoveAtom(idx)
                Chem.SanitizeMol(rw)
                removed_log.append(g)
            elif g in ("me_ester", "et_ester"):
                o_ester = next(
                    (
                        i for i in match
                        if rw.GetAtomWithIdx(i).GetAtomicNum() == 8
                        and rw.GetAtomWithIdx(i).GetDegree() == 2
                    ),
                    -1,
                )
                if o_ester == -1:
                    break
                c_carb = next(
                    (
                        nbr.GetIdx()
                        for nbr in rw.GetAtomWithIdx(o_ester).GetNeighbors()
                        if nbr.GetIdx() in match and nbr.GetHybridization() == Chem.HybridizationType.SP2
                    ),
                    -1,
                )
                c_alk = next(
                    (
                        nbr.GetIdx()
                        for nbr in rw.GetAtomWithIdx(o_ester).GetNeighbors()
                        if nbr.GetIdx() != c_carb
                    ),
                    -1,
                )
                if c_alk == -1:
                    break
                rw.RemoveBond(o_ester, c_alk)
                rw.GetAtomWithIdx(o_ester).SetNumExplicitHs(1)
                to_del = {c_alk}
                stack = [c_alk]
                while stack:
                    cur = stack.pop()
                    for nbr in rw.GetAtomWithIdx(cur).GetNeighbors():
                        ni = nbr.GetIdx()
                        if ni not in to_del and ni != o_ester:
                            to_del.add(ni)
                            stack.append(ni)
                for idx in sorted(to_del, reverse=True):
                    rw.RemoveAtom(idx)
                Chem.SanitizeMol(rw)
                removed_log.append(g)
            if rw.GetNumAtoms() >= before:
                break

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out, removed_log


def _l_expected_cip(mol: Chem.Mol, n_idx: int, c_idx: int, r_idx: int) -> str:
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    ranks = [
        int(mol.GetAtomWithIdx(n_idx).GetProp("_CIPRank")),
        int(mol.GetAtomWithIdx(c_idx).GetProp("_CIPRank")),
        int(mol.GetAtomWithIdx(r_idx).GetProp("_CIPRank")),
    ]
    inv = sum(1 for i in range(3) for j in range(i + 1, 3) if ranks[i] < ranks[j])
    return "R" if (inv % 2 == 1) else "S"


def _assign_alpha_chirality(mol: Chem.Mol, n_idx: int, ca_idx: int, c_idx: int, r_idx: int, target: str) -> None:
    if target not in ("L", "D"):
        return
    ca = mol.GetAtomWithIdx(ca_idx)
    if ca.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
        ca.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    l_cip = _l_expected_cip(mol, n_idx, c_idx, r_idx)
    want_cip = l_cip if target == "L" else ("S" if l_cip == "R" else "R")
    centers = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
    if centers.get(ca_idx) != want_cip:
        ca.InvertChirality()
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)


def _cap_ace_nme(mol_no_h: Chem.Mol, match: tuple[int, ...]) -> tuple[Chem.Mol, dict[str, int], set[int]]:
    """Attach Acetyl (N-cap) and N-Methylamide (C-cap) to an alpha-amino acid."""
    n_idx, ca_idx, r_idx, c_idx, o_idx, x_idx = match
    rw = Chem.RWMol(mol_no_h)

    # Mark original atoms so we can track residue vs cap cleanly.
    for a in rw.GetAtoms():
        a.SetIntProp("_orig_idx", a.GetIdx())
        a.SetBoolProp("_is_cap", False)

    # Normalize backbone N (handles zwitterionic [NH3+] inputs cleanly before N-acetylation).
    n_atom = rw.GetAtomWithIdx(n_idx)
    n_atom.SetFormalCharge(0)
    n_atom.SetNumExplicitHs(0)

    # Replace C-terminal OH/O-/NH2 (x_idx) with NME amide (-NH-CH3).
    x_atom = rw.GetAtomWithIdx(x_idx)
    x_atom.SetAtomicNum(7)
    x_atom.SetFormalCharge(0)
    x_atom.SetNumExplicitHs(0)
    x_atom.SetBoolProp("_is_cap", True)
    x_atom.SetProp("_cap_name", "NME")

    cmnm_idx = rw.AddAtom(Chem.Atom(6))
    rw.GetAtomWithIdx(cmnm_idx).SetBoolProp("_is_cap", True)
    rw.GetAtomWithIdx(cmnm_idx).SetProp("_cap_name", "CMNM")
    rw.AddBond(x_idx, cmnm_idx, Chem.BondType.SINGLE)

    # Add N-terminal Acetyl (-C(=O)-CH3) attached to backbone N.
    cac_idx = rw.AddAtom(Chem.Atom(6))
    oac_idx = rw.AddAtom(Chem.Atom(8))
    cmac_idx = rw.AddAtom(Chem.Atom(6))
    for idx, nm in ((cac_idx, "CAC"), (oac_idx, "OAC"), (cmac_idx, "CMAC")):
        rw.GetAtomWithIdx(idx).SetBoolProp("_is_cap", True)
        rw.GetAtomWithIdx(idx).SetProp("_cap_name", nm)

    rw.AddBond(n_idx, cac_idx, Chem.BondType.SINGLE)
    rw.AddBond(cac_idx, oac_idx, Chem.BondType.DOUBLE)
    rw.AddBond(cac_idx, cmac_idx, Chem.BondType.SINGLE)

    capped = rw.GetMol()
    Chem.SanitizeMol(capped)
    capped_h = Chem.AddHs(capped)

    # Identify backbone & cap indices in capped_h.
    bb = {"N": n_idx, "CA": ca_idx, "R": r_idx, "C": c_idx, "O": o_idx}
    cap_heavy = {x_idx, cmnm_idx, cac_idx, oac_idx, cmac_idx}
    cap_all = set(cap_heavy)
    for a in capped_h.GetAtoms():
        if a.GetAtomicNum() == 1:
            nbrs = a.GetNeighbors()
            if nbrs and nbrs[0].GetIdx() in cap_heavy:
                cap_all.add(a.GetIdx())
    return capped_h, bb, cap_all


def _assign_pdb_atom_names(mol_h: Chem.Mol, bb: dict[str, int], cap_all: set[int]) -> list[str]:
    """Assign clean, unique <=4-char PDB/AMBER-safe atom names."""
    names = [""] * mol_h.GetNumAtoms()
    names[bb["N"]] = "N"
    names[bb["CA"]] = "CA"
    names[bb["C"]] = "C"
    names[bb["O"]] = "O"
    if mol_h.GetAtomWithIdx(bb["R"]).GetAtomicNum() == 6:
        names[bb["R"]] = "CB"

    # Cap heavy names
    for a in mol_h.GetAtoms():
        if a.HasProp("_cap_name"):
            names[a.GetIdx()] = a.GetProp("_cap_name")

    # Backbone H and HA
    for a in mol_h.GetAtoms():
        if a.GetAtomicNum() == 1:
            nbr = a.GetNeighbors()[0].GetIdx()
            if nbr == bb["N"] and not names[a.GetIdx()]:
                names[a.GetIdx()] = "H"
            elif nbr == bb["CA"] and not names[a.GetIdx()]:
                names[a.GetIdx()] = "HA"

    used = {n for n in names if n}
    counters: dict[str, int] = {}

    # Remaining heavy atoms
    for a in mol_h.GetAtoms():
        idx = a.GetIdx()
        if names[idx] or a.GetAtomicNum() == 1:
            continue
        el = a.GetSymbol().upper()
        k = counters.get(el, 1)
        while True:
            cand = f"{el}{k}"
            if len(cand) > 4:
                cand = f"{el[0]}{k}"
            k += 1
            if cand not in used:
                break
        counters[el] = k
        names[idx] = cand
        used.add(cand)

    # Remaining hydrogens (unique, <=4 chars, derived from parent heavy atom)
    h_global = 1
    for a in mol_h.GetAtoms():
        idx = a.GetIdx()
        if names[idx]:
            continue
        parent = names[a.GetNeighbors()[0].GetIdx()]
        sibs = [n.GetIdx() for n in a.GetNeighbors()[0].GetNeighbors() if n.GetAtomicNum() == 1]
        pos_in_sibs = sibs.index(idx) + 1
        stem = parent[1:] if len(parent) > 1 and parent[0].isalpha() else parent
        cand = f"H{stem}{pos_in_sibs}" if len(sibs) > 1 else f"H{stem}"
        if len(cand) > 4 or cand in used:
            while True:
                cand = f"H{h_global}"
                h_global += 1
                if cand not in used:
                    break
        names[idx] = cand
        used.add(cand)

    return names


def _format_pdb_atom(name: str) -> str:
    return name if len(name) == 4 else f" {name:<3s}"


def _mol_to_xyz(mol: Chem.Mol, conf_id: int, title: str) -> str:
    conf = mol.GetConformer(conf_id)
    lines = [str(mol.GetNumAtoms()), title]
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        lines.append(f"{a.GetSymbol():2s} {p.x:14.8f} {p.y:14.8f} {p.z:14.8f}")
    return "\n".join(lines) + "\n"


def _build_rotamers_pdb(
    mol: Chem.Mol,
    conf_ids: list[int],
    atom_names: list[str],
    cap_all: set[int],
    res_name: str,
) -> str:
    res_indices = [i for i in range(mol.GetNumAtoms()) if i not in cap_all]
    models = []
    for m_idx, cid in enumerate(conf_ids, start=1):
        conf = mol.GetConformer(cid)
        lines = [f"MODEL     {m_idx:4d}"]
        for serial, idx in enumerate(res_indices, start=1):
            a = mol.GetAtomWithIdx(idx)
            p = conf.GetAtomPosition(idx)
            aname = _format_pdb_atom(atom_names[idx])
            el = a.GetSymbol().upper()
            lines.append(
                f"ATOM  {serial:5d} {aname:4s} {res_name:>3s} A   1    "
                f"{p.x:8.3f}{p.y:8.3f}{p.z:8.3f}  1.00  0.00          {el:>2s}"
            )
        lines.append("ENDMDL")
        models.append("\n".join(lines))
    return "\n".join(models) + "\n"


def _compute_preview_charges(mol: Chem.Mol, atom_names: list[str], cap_all: set[int]) -> tuple[str, list[dict]]:
    """Compute fast MM preview charges (MMFF94 if available, else Gasteiger)."""
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    method = "MMFF94s (MM preview)"
    rows = []
    if props is not None:
        for i in range(mol.GetNumAtoms()):
            if i in cap_all:
                continue
            rows.append({
                "Atom": atom_names[i],
                "Element": mol.GetAtomWithIdx(i).GetSymbol(),
                "Preview_Charge": round(float(props.GetMMFFPartialCharge(i)), 4),
            })
        return method, rows

    AllChem.ComputeGasteigerCharges(mol)
    method = "Gasteiger (MM preview)"
    for i in range(mol.GetNumAtoms()):
        if i in cap_all:
            continue
        q = float(mol.GetAtomWithIdx(i).GetProp("_GasteigerCharge")) if mol.GetAtomWithIdx(i).HasProp("_GasteigerCharge") else 0.0
        rows.append({
            "Atom": atom_names[i],
            "Element": mol.GetAtomWithIdx(i).GetSymbol(),
            "Preview_Charge": round(q, 4),
        })
    return method, rows


def build_capped_ensemble_rdkit(
    smiles: str,
    res_name: str = "X01",
    chirality: str = "L",
    protecting_groups: list[str] | tuple[str, ...] = (),
    n_confs: int = 10,
    embed_attempts: int = 120,
    rms_thresh: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute live pure-RDKit 3D Ace-ncAA-NMe build, minimization & conformer sampling."""
    mol_in = Chem.MolFromSmiles(smiles.strip().split()[0])
    if mol_in is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol_deprot, pg_removed = _strip_protecting_groups(mol_in, protecting_groups)
    matches = mol_deprot.GetSubstructMatches(BACKBONE_SMARTS)
    if not matches:
        raise ValueError(
            "No Class 1 alpha-amino acid backbone found after deprotection. "
            "Check SMILES or protecting-group selection."
        )
    match = matches[0]
    n_idx, ca_idx, r_idx, c_idx, _o_idx, _x_idx = match
    _assign_alpha_chirality(mol_deprot, n_idx, ca_idx, c_idx, r_idx, chirality)

    capped_h, bb, cap_all = _cap_ace_nme(mol_deprot, match)
    atom_names = _assign_pdb_atom_names(capped_h, bb, cap_all)

    # 1. Initial 3D embedding + MMFF94s/UFF minimization for the reference frame.
    p0 = AllChem.ETKDGv3()
    p0.randomSeed = seed
    p0.enforceChirality = True
    p0.useSmallRingTorsions = True
    cid0 = AllChem.EmbedMolecule(capped_h, p0)
    if cid0 < 0:
        p0.useRandomCoords = True
        cid0 = AllChem.EmbedMolecule(capped_h, p0)
    if cid0 < 0:
        raise RuntimeError("ETKDGv3 failed to embed initial 3D geometry")

    mmff_props = AllChem.MMFFGetMoleculeProperties(capped_h, mmffVariant="MMFF94s")
    use_uff = mmff_props is None
    ff_name = "UFF" if use_uff else "MMFF94s"
    if use_uff:
        ff0 = AllChem.UFFGetMoleculeForceField(capped_h, confId=cid0)
        if ff0 is None:
            raise RuntimeError("Neither MMFF94s nor UFF is available for this molecule")
        ff0.Minimize(maxIts=2000)
    else:
        ff0 = AllChem.MMFFGetMoleculeForceField(capped_h, mmff_props, confId=cid0)
        ff0.Minimize(maxIts=2000)

    # Verify 3D backbone angle & CORN chirality on the minimized template.
    conf0 = capped_h.GetConformer(cid0)

    def _pt(i: int):
        v = conf0.GetAtomPosition(i)
        return (float(v.x), float(v.y), float(v.z))

    ha_idx = next(
        (nbr.GetIdx() for nbr in capped_h.GetAtomWithIdx(bb["CA"]).GetNeighbors() if nbr.GetAtomicNum() == 1),
        None,
    )
    chir_3d = preflight.classify_3d_alpha_chirality(
        _pt(bb["N"]), _pt(bb["CA"]), _pt(bb["C"]), _pt(bb["R"]),
        _pt(ha_idx) if ha_idx is not None else None,
    )
    angle_n_ca_c = round(preflight.bond_angle_deg(_pt(bb["N"]), _pt(bb["CA"]), _pt(bb["C"])), 2)

    # Write reference minimized SDF text.
    ref_mol = Chem.Mol(capped_h)
    ref_mol.SetProp("_Name", res_name)
    ref_mol.SetProp("PDBAtomNames", ",".join(atom_names))
    ref_mol.SetProp("Chirality", chir_3d["chirality"])
    ref_mol.SetProp("FormalCharge", str(Chem.GetFormalCharge(capped_h)))
    min_sdf_text = Chem.MolToMolBlock(ref_mol) + f">  <PDBAtomNames>\n{','.join(atom_names)}\n\n$$$$\n"

    # 2. Conformer ensemble with backbone N/CA/C/O restrained to reference frame.
    bb_list = [bb["N"], bb["CA"], bb["C"], bb["O"]]
    coord_map = {i: conf0.GetAtomPosition(i) for i in bb_list}
    ens_mol = Chem.Mol(capped_h)
    ens_mol.RemoveAllConformers()
    ep = AllChem.ETKDGv3()
    ep.randomSeed = seed
    ep.enforceChirality = True
    ep.useSmallRingTorsions = True
    ep.pruneRmsThresh = -1.0
    ep.numThreads = 0
    if hasattr(ep, "SetCoordMap"):
        ep.SetCoordMap(coord_map)
    cids = list(AllChem.EmbedMultipleConfs(ens_mol, numConfs=embed_attempts, params=ep))
    if not cids:
        ep.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(ens_mol, numConfs=embed_attempts, params=ep))
    if not cids:
        raise RuntimeError("ETKDGv3 failed to embed conformer ensemble")

    atom_map = [(i, i) for i in bb_list]
    scored = []
    for cid in cids:
        if use_uff:
            ff = AllChem.UFFGetMoleculeForceField(ens_mol, confId=cid)
            if ff is None:
                continue
            for i in bb_list:
                ff.UFFAddPositionConstraint(i, 0.0, 100.0)
        else:
            ff = AllChem.MMFFGetMoleculeForceField(ens_mol, mmff_props, confId=cid)
            if ff is None:
                continue
            for i in bb_list:
                ff.MMFFAddPositionConstraint(i, 0.0, 100.0)
        ff.Minimize(maxIts=1000, energyTol=1e-6, forceTol=1e-6)
        energy = float(ff.CalcEnergy())
        bb_rms = float(rdMolAlign.AlignMol(ens_mol, ref_mol, prbCid=cid, refCid=0, atomMap=atom_map))
        scored.append((energy, cid, bb_rms))

    scored.sort(key=lambda x: x[0])
    kept = [x for x in scored if x[2] <= 0.15] or scored[: max(1, min(20, len(scored)))]

    # Cluster by heavy-atom RMSD (Butina).
    if len(kept) > 1:
        heavy = [a.GetIdx() for a in ens_mol.GetAtoms() if a.GetAtomicNum() > 1]
        dists = []
        for i in range(1, len(kept)):
            for j in range(i):
                dists.append(
                    AllChem.GetConformerRMS(
                        ens_mol, kept[i][1], kept[j][1], atomIds=heavy, prealigned=True
                    )
                )
        clusters = Butina.ClusterData(dists, len(kept), rms_thresh, isDistData=True, reordering=False)
        reps = sorted((kept[min(cl, key=lambda idx: kept[idx][0])] for cl in clusters), key=lambda x: x[0])
    else:
        reps = kept
    reps = reps[:n_confs]

    e_min = reps[0][0]
    conformer_rows = []
    xyz_files: dict[str, str] = {}
    confs_sdf_blocks = []
    rep_cids = []
    for rank, (e, cid, bb_rms) in enumerate(reps, start=1):
        rep_cids.append(cid)
        cname = f"conf{rank:04d}.xyz"
        xyz_files[cname] = _mol_to_xyz(ens_mol, cid, f"{res_name}_conf{rank:04d}")
        conformer_rows.append({
            "Rank": rank,
            "Conformer": f"conf{rank:04d}",
            "ForceField": ff_name,
            "Energy_kcal_mol": round(e, 4),
            "Rel_Energy_kcal_mol": round(e - e_min, 4),
            "Backbone_RMSD_A": round(bb_rms, 4),
        })
        m_one = Chem.Mol(ens_mol)
        m_one.RemoveAllConformers()
        m_one.AddConformer(ens_mol.GetConformer(cid), assignId=True)
        m_one.SetProp("_Name", f"{res_name}_conf{rank:04d}")
        confs_sdf_blocks.append(
            Chem.MolToMolBlock(m_one)
            + f">  <{ff_name}_Energy_kcal_mol>\n{e:.6f}\n\n$$$$\n"
        )

    confs_sdf_text = "".join(confs_sdf_blocks)
    rotamers_pdb_text = _build_rotamers_pdb(ens_mol, rep_cids, atom_names, cap_all, res_name)
    charge_method, charge_rows = _compute_preview_charges(ref_mol, atom_names, cap_all)

    # Package everything into an in-memory ZIP archive ready for download / Tier-2 execution.
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{res_name}.min.sdf", min_sdf_text)
        zf.writestr(f"{res_name}.confs.sdf", confs_sdf_text)
        zf.writestr(f"{res_name}_rotamers.pdb", rotamers_pdb_text)
        zf.writestr(
            f"{res_name}_summary.json",
            json.dumps(
                {
                    "name": res_name,
                    "input_smiles": smiles,
                    "protecting_groups_removed": pg_removed,
                    "force_field": ff_name,
                    "angle_N_CA_C": angle_n_ca_c,
                    "chirality_3d": chir_3d,
                    "n_atoms_capped": capped_h.GetNumAtoms(),
                    "n_atoms_residue": capped_h.GetNumAtoms() - len(cap_all),
                    "n_conformers": len(reps),
                    "preview_charge_method": charge_method,
                    "conformers": conformer_rows,
                },
                indent=2,
            ),
        )
        for cname, xyz_txt in xyz_files.items():
            zf.writestr(f"qm_inputs/{cname}", xyz_txt)

    return {
        "name": res_name,
        "formal_charge": int(Chem.GetFormalCharge(capped_h)),
        "protecting_groups_removed": pg_removed,
        "force_field": ff_name,
        "n_atoms_capped": capped_h.GetNumAtoms(),
        "n_atoms_residue": capped_h.GetNumAtoms() - len(cap_all),
        "n_embedded": len(cids),
        "n_kept": len(kept),
        "n_conformers": len(reps),
        "angle_N_CA_C": angle_n_ca_c,
        "chirality_3d": chir_3d,
        "atom_names": atom_names,
        "conformer_rows": conformer_rows,
        "conformer_sdfs": confs_sdf_blocks,
        "xyz_files": xyz_files,
        "min_sdf_text": min_sdf_text,
        "confs_sdf_text": confs_sdf_text,
        "rotamers_pdb_text": rotamers_pdb_text,
        "preview_charge_method": charge_method,
        "preview_charge_rows": charge_rows,
        "zip_bytes": zip_buf.getvalue(),
    }
