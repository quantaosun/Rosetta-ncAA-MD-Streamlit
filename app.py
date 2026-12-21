"""Interactive Streamlit Workbench & PyRosetta/AMBER Validation Platform for Rosetta-ncAA-MD-Streamlit.

100% residue-agnostic: works identically for arbitrary non-canonical amino acids
(0, 1, or 100+ published sets across any charge state, chirality, or chemical family).

Dual-runtime architecture:
  * Full Local / Server Mode (conda `rosetta` + `ncaa-qm` detected):
      Executes all 8 stages of `ncaa_parameterization.ipynb` live inside the GUI
      (Preflight -> Prototype/Minimized .params -> MM Minimize -> Conformers +
      PDB_ROTAMERS -> Psi4 QM -> Multi-conformer PyRESP + ff14SB-safe AMBER ->
      Fail-Closed PyRosetta + tleap Validation -> Publish) AND runs the live
      PyRosetta Linear / Head-to-Tail Cyclic Peptide FastRelax + OpenMM Test Bench.
  * Streamlit Community Cloud Light Mode (pip-only Python 3.12):
      Automatically detects absent conda engines, executes live pure-RDKit
      Preflight + 3D Ace-ncAA-NMe build + MMFF94s/UFF minimization + ETKDGv3
      conformer ensemble + PDB_ROTAMERS + ZIP export, and emits ready-to-run
      Tier-2 CLI scripts.
"""

from __future__ import annotations

import base64
import html
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
SCRIPTS_NCAA = ROOT / "scripts" / "ncaa"
if str(SCRIPTS_NCAA) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_NCAA))

SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".streamlit"}
PROTECTING_GROUPS = [
    "boc", "fmoc", "cbz", "ace", "tf", "bn", "me_ester", "et_ester", "tbdms", "phth",
]
RDKIT_BUILDER_PGS = {"boc", "fmoc", "cbz", "ace", "tf", "me_ester", "et_ester"}

PRESET_NCAAS: dict[str, tuple[str, str, str, list[str]]] = {
    "Custom SMILES": ("X01", "", "L", []),
    "4-Iodophenylalanine (Z > 36 auto def2-SVP)": ("XIP", "N[C@@H](Cc1ccc(I)cc1)C(=O)O", "L", []),
    "3-Methoxyphenylalanine (L-aromatic ether)": ("X3M", "COC1=CC=CC(C[C@@H](N)C(=O)O)=C1", "L", []),
    "D-Naphthylalanine (D-chirality aromatic)": ("XDN", "N[C@H](Cc1ccc2ccccc2c1)C(=O)O", "D", []),
    "Cationic Lysine analog (+1 auto charge)": ("XKS", "N[C@@H](CCCC[NH3+])C(=O)O", "L", []),
    "Anionic Glutamate analog (-1 auto charge)": ("XGL", "O=C([O-])CC[C@@H](N)C(=O)O", "L", []),
    "Cyclohexylalanine (saturated ring -> PDB_ROTAMERS)": ("XCH", "N[C@@H](CC1CCCCC1)C(=O)O", "L", []),
    "Side-chain N-methylamide (deprotection safety)": ("XAM", "N[C@@H](CC(=O)NC)C(=O)O", "L", []),
    "4-Boronophenylalanine (MMFF94s -> UFF fallback)": ("XBP", "N[C@@H](Cc1ccc(B(O)O)cc1)C(=O)O", "L", []),
    "Boc-L-Alanine (protecting-group removal)": ("XBC", "CC(C)(C)OC(=O)N[C@@H](C)C(=O)O", "L", ["boc"]),
    "Cbz-L-Alanine (protecting-group removal)": ("XCB", "O=C(OCc1ccccc1)N[C@@H](C)C(=O)O", "L", ["cbz"]),
    "N-Methylalanine (Class 2 — fail-fast gate demo)": ("XNM", "CN[C@@H](C)C(=O)O", "L", []),
    "Aib α,α-disubstituted (Class 2 — fail-fast gate demo)": ("XAB", "CC(C)(N)C(=O)O", "L", []),
}

PRESET_WHOLE_PEPTIDES: dict[str, tuple[str, str]] = {
    "Custom Whole Peptide SMILES": ("", "Paste any linear or cyclic peptide SMILES (or draw it in Ketcher)."),
    "Cyclic pentapeptide with Published 3YM: cyclo(3YM-ASN-PRO-ALA-GLY)": (
        "COc1cc(C[C@H]2NC(=O)CNC(=O)[C@H](C)NC(=O)[C@@H]3CCCN3C(=O)[C@H](CC(N)=O)NC2=O)ccc1O",
        "Auto-matches published QM/RESP 3YM (3-Methoxy-L-Tyr); 0 novel QM runs needed!",
    ),
    "Multi-ncAA macrocycle (2x 4-IodPhe + D-NapAla): cyclo(ALA-X01-LEU-X01-X02-PRO)": (
        "C[C@@H]1NC(=O)[C@@H]2CCCN2C(=O)[C@@H](Cc2ccc3ccccc3c2)NC(=O)[C@H](Cc2ccc(I)cc2)NC(=O)[C@H](CC(C)C)NC(=O)[C@H](Cc2ccc(I)cc2)NC1=O",
        "Auto-deduplicates repeated 4-Iodo-L-Phe (X01, def2-SVP) + detects D-NaphthylAla (X02, D-chirality).",
    ),
    "Tetrazole-linker macrocycle (Nle + 4-F-Phe + D-PRO + 1,5-tetrazole linker): cyclo(X01-X02-GLY-GLY-VAL-TYR-DPRO-TRP-X03)": (
        "CCCC[C@@H]1NC(=O)[C@H](Cc2ccc(F)cc2)NC(=O)[C@H](Cc2c[nH]c3ccccc23)NC(=O)[C@H]2CCCN2C(=O)[C@H](Cc2ccc(O)cc2)NC(=O)[C@H](C(C)C)NC(=O)CNC(=O)CNC(=O)CCn2nnnc2CCNC1=O",
        "Public showcase macrocycle with 2 α-ncAAs (L-Norleucine, 4-F-L-Phe), D-Pro, and a Zabrocki (1988) 1,5-disubstituted tetrazole cis-amide mimic backbone linker (NON_ALPHA_LINKER).",
    ),
    "Disulfide-bridged cyclic peptide (Pep2MARS block detector): BLK1-ALA-GLY-BLK1": (
        "N[C@@H]1CSSC[C@H](C(=O)O)NC(=O)CNC(=O)[C@H](C)NC1=O",
        "Detects covalent disulfide sidechain crosslink as a multi-residue block (BLK1) per Pep2MARS.",
    ),
}

st.set_page_config(
    page_title="Rosetta-ncAA-MD-Streamlit",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Clean, minimal scientific workbench theme (neutral white/slate, single muted accent) */
.stApp {
    background: #ffffff;
    color: #1e293b;
}
[data-testid="stSidebar"] {
    background: #f8fafc;
    border-right: 1px solid #e2e8f0;
}
[data-testid="stExpander"],
[data-testid="stMetric"],
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border-color: #e2e8f0;
    border-radius: 6px;
}
[data-testid="stMetric"] {
    padding: 0.55rem 0.8rem;
    border: 1px solid #e2e8f0;
}
.hero {
    padding: 0.25rem 0 0.85rem 0;
    border-bottom: 1px solid #e2e8f0;
    background: transparent;
    color: #0f172a;
    margin-bottom: 0.85rem;
}
.hero .eyebrow {
    text-transform: uppercase;
    letter-spacing: .08em;
    font-size: .72rem;
    font-weight: 600;
    color: #64748b;
    margin-bottom: .30rem;
}
.hero h1 { font-size: 1.50rem; font-weight: 600; margin: 0 0 .35rem; color: #0f172a; }
.hero p { font-size: .90rem; color: #475569; margin: 0; max-width: 980px; line-height: 1.5; }
.hero code {
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.08rem 0.30rem;
    border-radius: 3px;
    font-size: 0.84em;
}
.badge {
    display: inline-block;
    padding: .14rem .50rem;
    border-radius: 4px;
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
    font-size: .73rem;
    font-weight: 500;
    margin: 0 .28rem .22rem 0;
}
.badge-ok { background: #f0fdf4; color: #166534; border-color: #bbf7d0; }
.badge-warn { background: #fffbeb; color: #92400e; border-color: #fde68a; }
.badge-fail { background: #fef2f2; color: #991b1b; border-color: #fecaca; }
.badge-info { background: #eff6ff; color: #1e40af; border-color: #bfdbfe; }
.runtime-strip {
    padding: .45rem .75rem;
    border-radius: 6px;
    border: 1px solid #e2e8f0;
    background: #f8fafc;
    margin-bottom: 0.85rem;
}

/* Compact zero-flash job monitor */
.cg-monitor-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    padding: 0.50rem 0.80rem;
    border-radius: 6px;
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #e2e8f0;
    font-size: 0.88rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
}
.cg-monitor-meta {
    font-weight: 400;
    color: #64748b;
    font-size: 0.80rem;
}
.cg-stepper {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin: 0.35rem 0 0.55rem 0;
}
.cg-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.52rem;
    border-radius: 4px;
    font-size: 0.73rem;
    font-weight: 500;
    border: 1px solid #e2e8f0;
}
.cg-done { background: #f0fdf4; color: #166534; border-color: #bbf7d0; }
.cg-run  { background: #eff6ff; color: #1e40af; border-color: #bfdbfe; }
.cg-pend { background: #f8fafc; color: #64748b; border-color: #e2e8f0; }
.cg-fail { background: #fef2f2; color: #991b1b; border-color: #fecaca; }
.cg-console {
    height: 230px;
    overflow-y: auto;
    display: flex;
    flex-direction: column-reverse;
    background: #0f172a;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 0.65rem 0.85rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    line-height: 1.42;
}
.cg-console pre {
    margin: 0;
    padding: 0;
    background: transparent !important;
    color: inherit !important;
    border: none !important;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: inherit;
    font-size: inherit;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Runtime & environment detection (fast, zero heavy PyRosetta import in GUI)
# --------------------------------------------------------------------------- #
def _candidate_rosetta_pythons(custom_py: str | None = None) -> list[Path]:
    cands: list[Path] = []
    if custom_py and custom_py.strip():
        cands.append(Path(custom_py.strip()).expanduser())
    cands.append(Path(sys.executable))
    env_override = os.environ.get("ROSETTA_PYTHON")
    if env_override:
        cands.append(Path(env_override).expanduser())
    for base in (
        Path("/opt/homebrew/Caskroom/miniforge/base"),
        Path("/opt/homebrew/Caskroom/miniconda/base"),
        Path.home() / "miniforge3",
        Path.home() / "miniconda3",
        Path.home() / "anaconda3",
        Path("/opt/conda"),
    ):
        cands.append(base / "envs" / "rosetta" / "bin" / "python")
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in cands:
        key = str(p)
        if key not in seen and p.is_file():
            seen.add(key)
            uniq.append(p)
    return uniq


def _probe_python_capabilities(py_path: Path) -> dict[str, Any]:
    """Check packages & sibling AmberTools binaries for a candidate Python interpreter."""
    if py_path.resolve() == Path(sys.executable).resolve():
        pyrosetta_ok = importlib.util.find_spec("pyrosetta") is not None
        openmm_ok = importlib.util.find_spec("openmm") is not None
        rdkit_ok = importlib.util.find_spec("rdkit") is not None
    else:
        probe = (
            "import importlib.util, json; "
            "print(json.dumps({"
            "'pyrosetta': importlib.util.find_spec('pyrosetta') is not None, "
            "'openmm': importlib.util.find_spec('openmm') is not None, "
            "'rdkit': importlib.util.find_spec('rdkit') is not None"
            "}))"
        )
        try:
            r = subprocess.run([str(py_path), "-c", probe], capture_output=True, text=True, timeout=6)
            data = json.loads(r.stdout.strip()) if r.returncode == 0 else {}
        except Exception:
            data = {}
        pyrosetta_ok = bool(data.get("pyrosetta"))
        openmm_ok = bool(data.get("openmm"))
        rdkit_ok = bool(data.get("rdkit"))

    bin_dir = py_path.parent
    amber_bins = {}
    for tool in ("antechamber", "parmchk2", "prepgen", "tleap", "py_resp.py"):
        sibling = bin_dir / tool
        found = str(sibling) if sibling.is_file() else shutil.which(tool)
        amber_bins[tool] = found

    return {
        "python": str(py_path),
        "rdkit": rdkit_ok,
        "pyrosetta": pyrosetta_ok,
        "openmm": openmm_ok,
        "amber_bins": amber_bins,
        "amber_all": all(amber_bins.values()),
        "tleap": amber_bins["tleap"],
    }


@st.cache_data(ttl=30, show_spinner=False)
def detect_runtime(custom_compute_py: str = "", qm_env_name: str = "ncaa-qm") -> dict[str, Any]:
    rdkit_ver = None
    try:
        import rdkit  # noqa: F401
        rdkit_ver = getattr(rdkit, "__version__", "installed")
    except Exception:
        pass
    py3dmol_ok = importlib.util.find_spec("py3Dmol") is not None

    best_probe: dict[str, Any] | None = None
    best_score = -1
    for cand in _candidate_rosetta_pythons(custom_compute_py):
        probe = _probe_python_capabilities(cand)
        score = (
            (4 if probe["pyrosetta"] else 0)
            + (3 if probe["amber_all"] else 0)
            + (2 if probe["openmm"] else 0)
            + (1 if probe["rdkit"] else 0)
        )
        if score > best_score:
            best_score = score
            best_probe = probe
            if score >= 10:
                break

    if best_probe is None:
        best_probe = _probe_python_capabilities(Path(sys.executable))

    paper_repo = None
    rosetta_src = None
    try:
        import ncaa_pipeline as ncaa
        pr = ncaa.find_paper_repo(None)
        if pr and pr.is_dir():
            paper_repo = str(pr)
        rs = ncaa.find_rosetta_source(None)
        if rs and rs.is_dir():
            rosetta_src = str(rs)
    except Exception:
        pass

    # Locate Psi4 Python (either in dedicated qm_env_name conda env or directly in active/compute Python).
    qm_python = None
    qm_candidates: list[Path] = []
    if os.environ.get("NCAA_QM_PYTHON"):
        qm_candidates.append(Path(os.environ["NCAA_QM_PYTHON"]).expanduser())
    # Sibling conda env relative to compute_python (e.g. .../envs/rosetta/bin/python -> .../envs/ncaa-qm/bin/python)
    comp_py = Path(best_probe["python"])
    if comp_py.parent.name == "bin" and comp_py.parent.parent.parent.name == "envs":
        qm_candidates.append(comp_py.parent.parent.parent / qm_env_name / "bin" / "python")
    for base in (
        Path("/opt/homebrew/Caskroom/miniforge/base"),
        Path("/opt/homebrew/Caskroom/miniconda/base"),
        Path.home() / "miniforge3",
        Path.home() / "miniconda3",
        Path.home() / "anaconda3",
        Path("/opt/conda"),
    ):
        qm_candidates.append(base / "envs" / qm_env_name / "bin" / "python")

    psi4_ok = False
    for qcand in qm_candidates:
        if qcand.is_file():
            try:
                r = subprocess.run(
                    [str(qcand), "-c", "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('psi4') else 1)"],
                    capture_output=True,
                    timeout=5,
                )
                if r.returncode == 0:
                    qm_python = str(qcand)
                    psi4_ok = True
                    break
            except Exception:
                pass
    if not psi4_ok and importlib.util.find_spec("psi4") is not None:
        qm_python = sys.executable
        psi4_ok = True

    can_rdkit = rdkit_ver is not None
    can_prototype = bool(best_probe["rdkit"] and paper_repo and rosetta_src)
    can_qm = bool(psi4_ok)
    can_resp = bool(best_probe["amber_all"] and paper_repo)
    can_pyrosetta = bool(best_probe["pyrosetta"])
    can_amber_md = bool(best_probe["tleap"] and best_probe["openmm"])
    full_local = can_prototype and can_qm and can_resp and can_pyrosetta

    return {
        "mode": "local",
        "remote_url": None,
        "allow_publish": True,
        "gui_python": sys.executable,
        "compute_python": best_probe["python"],
        "rdkit_version": rdkit_ver,
        "py3dmol": py3dmol_ok,
        "pyrosetta": can_pyrosetta,
        "openmm": bool(best_probe["openmm"]),
        "amber_bins": best_probe["amber_bins"],
        "amber_all": bool(best_probe["amber_all"]),
        "tleap": best_probe["tleap"],
        "psi4": can_qm,
        "qm_python": qm_python,
        "paper_repo": paper_repo,
        "rosetta_source": rosetta_src,
        "can_rdkit": can_rdkit,
        "can_prototype": can_prototype,
        "can_qm": can_qm,
        "can_resp": can_resp,
        "can_pyrosetta": can_pyrosetta,
        "can_amber_md": can_amber_md,
        "full_local": full_local,
    }


@st.cache_data(ttl=20, show_spinner=False)
def probe_remote_worker(url: str, token: str) -> tuple[dict[str, Any] | None, str | None]:
    """Verify connection & fetch capabilities from a remote compute_server.py worker."""
    if not url.strip() or not token.strip():
        return None, None
    try:
        from remote_client import RemoteWorkerClient
        client = RemoteWorkerClient(url, token, timeout=10.0)
        caps = client.capabilities()
        return caps, None
    except Exception as exc:
        return None, str(exc)


def _get_secret_or_env(key: str) -> str:
    val = os.environ.get(key, "")
    if val:
        return val
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return ""


def render_runtime_strip(rt: dict[str, Any]) -> None:
    def _pill(label: str, ok: bool, ok_cls: str = "badge-ok") -> str:
        cls = ok_cls if ok else "badge-warn"
        mark = "✓" if ok else "✕"
        return f'<span class="badge {cls}">{mark} {label}</span>'

    if rt.get("mode") == "remote":
        mode_badge = '<span class="badge badge-ok">🌐 REMOTE COMPUTE WORKER ACTIVE</span>'
    elif rt["full_local"]:
        mode_badge = '<span class="badge badge-ok">FULL LOCAL / SERVER ENGINE ACTIVE</span>'
    elif rt["can_pyrosetta"] or rt["can_prototype"] or rt["can_qm"]:
        mode_badge = '<span class="badge badge-info">HYBRID ENGINE (PARTIAL CONDA)</span>'
    else:
        mode_badge = '<span class="badge badge-info">CLOUD LIGHT MODE · LIVE RDKIT 3D ENGINE</span>'

    pills = "".join([
        mode_badge,
        _pill(f"RDKit {rt['rdkit_version'] or ''}".strip(), rt["can_rdkit"]),
        _pill("PyRosetta", rt["can_pyrosetta"]),
        _pill("Psi4 QM", rt["can_qm"]),
        _pill("AmberTools", rt["amber_all"]),
        _pill("OpenMM", rt["openmm"]),
        _pill("ncaa_workflow", bool(rt.get("paper_repo") or rt.get("paper_repo_ok"))),
        _pill("Rosetta molfile_to_params", bool(rt.get("rosetta_source") or rt.get("rosetta_source_ok"))),
    ])
    st.markdown(f'<div class="runtime-strip">{pills}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached file & visualization helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_text(path_str: str) -> str:
    return Path(path_str).read_text(encoding="utf-8", errors="replace")


@st.cache_data(show_spinner=False)
def rel_files() -> list[Path]:
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files.append(rel)
    return files


def human_size(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} GB"


def ncaa_tags() -> list[Path]:
    base = ROOT / "params" / "ncaa"
    if not base.is_dir():
        return []
    return sorted(
        p for p in base.iterdir()
        if p.is_dir() and (p / "manifest.json").exists()
    )


def discover_workdirs() -> list[Path]:
    base = Path.home() / "ncaa_work"
    if not base.is_dir():
        return []
    found = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        if (d / "prototype").is_dir() or list(d.glob("*.params")):
            found.append(d)
    return found


def total_qm_conformers(tags: list[Path]) -> int:
    return sum(len(list((t / "qm").glob("*.opt.xyz"))) for t in tags if (t / "qm").is_dir())


def download_button(path: Path, label: str | None = None, key: str | None = None):
    data = path.read_bytes()
    suffix = path.suffix.lower()
    mime = {
        ".json": "application/json",
        ".csv": "text/csv",
        ".png": "image/png",
        ".md": "text/markdown",
        ".zip": "application/zip",
    }.get(suffix, "text/plain")
    st.download_button(
        label or f"Download {path.name}",
        data=data,
        file_name=path.name,
        mime=mime,
        key=key or f"dl-{path}",
    )


def _pil_to_png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def render_mol_2d_from_file(path_str: str, remove_hs: bool = True) -> bytes | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Draw
    except Exception:
        return None
    path = Path(path_str)
    mol = None
    if path.suffix.lower() == ".sdf":
        mol = Chem.MolFromMolFile(str(path), removeHs=remove_hs)
    elif path.suffix.lower() == ".pdb":
        mol = Chem.MolFromPDBFile(str(path), removeHs=remove_hs)
    if mol is None:
        return None
    mol2d = Chem.Mol(mol)
    AllChem.Compute2DCoords(mol2d)
    return _pil_to_png_bytes(Draw.MolToImage(mol2d, size=(680, 440)))


@st.cache_data(show_spinner=False)
def render_mol_2d_from_smiles(smiles: str, remove_hs: bool = True) -> bytes | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Draw
    except Exception:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if not remove_hs:
        mol = Chem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    return _pil_to_png_bytes(Draw.MolToImage(mol, size=(620, 380)))


def _center_pdb_for_display(
    pdb_text: str,
    cyclic_chain: str | None = None,
    find_cyclic_bond: bool = False,
) -> tuple[str, tuple[tuple[float, float, float], tuple[float, float, float]] | None]:
    """Shift PDB ATOM/HETATM coordinates to centroid (0,0,0) for centered 3D viewing,
    and optionally return the (C_last, N_first) coordinates of the cyclic peptide chain."""
    lines = pdb_text.splitlines()
    coords: list[tuple[float, float, float]] = []
    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            try:
                coords.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
            except ValueError:
                pass
    if not coords:
        return pdb_text, None

    cx = sum(p[0] for p in coords) / len(coords)
    cy = sum(p[1] for p in coords) / len(coords)
    cz = sum(p[2] for p in coords) / len(coords)

    out_lines: list[str] = []
    res_atoms: list[tuple[tuple[str, str], dict[str, tuple[float, float, float]]]] = []
    cur_key = None
    target_ch = cyclic_chain.strip().upper()[:1] if cyclic_chain else None

    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            try:
                x = float(ln[30:38]) - cx
                y = float(ln[38:46]) - cy
                z = float(ln[46:54]) - cz
                ln = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"
                if find_cyclic_bond:
                    ch = (ln[21:22].strip() or "A").upper()
                    if target_ch is None or ch == target_ch:
                        rkey = (ch, ln[22:27].strip())
                        an = ln[12:16].strip()
                        if rkey != cur_key:
                            res_atoms.append((rkey, {}))
                            cur_key = rkey
                        res_atoms[-1][1][an] = (x, y, z)
            except ValueError:
                pass
        out_lines.append(ln)

    closure_pts = None
    if find_cyclic_bond and len(res_atoms) >= 3:
        n1 = res_atoms[0][1].get("N")
        cn = res_atoms[-1][1].get("C")
        if n1 and cn:
            closure_pts = (cn, n1)
    return "\n".join(out_lines) + "\n", closure_pts


def _embed_responsive_3dmol(view, height: int) -> None:
    """Embed py3Dmol HTML cleanly sized to 100% of the Streamlit column width."""
    raw_html = view._make_html()
    responsive_css = (
        "<style>"
        "html, body { margin: 0; padding: 0; width: 100%; overflow: hidden; }"
        ".viewer_3Dmoljs, .viewer_3Dmoljs > div, .viewer_3Dmoljs canvas "
        "{ width: 100% !important; max-width: 100% !important; }"
        "</style>"
    )
    components.html(responsive_css + raw_html, height=height + 12, scrolling=False)


def render_mol_3d(
    data: str,
    fmt: str,
    height: int = 460,
    peptide_style: bool = False,
    highlight_resn: str | None = None,
    is_cyclic: bool = False,
    show_cartoon: bool | None = None,
) -> None:
    try:
        import py3Dmol
    except Exception:
        st.warning("py3Dmol is not available in this environment (`pip install py3Dmol`).")
        return

    disp_data = data
    closure_pts = None
    if fmt == "pdb":
        disp_data, closure_pts = _center_pdb_for_display(data, find_cyclic_bond=is_cyclic)

    view = py3Dmol.view(width="100%", height=height)
    view.addModel(disp_data, fmt)
    if peptide_style:
        use_cartoon = (not is_cyclic) if show_cartoon is None else show_cartoon
        if use_cartoon:
            view.setStyle({}, {"cartoon": {"color": "spectrum", "opacity": 0.8}, "stick": {"radius": 0.14}})
        else:
            # For cyclic macrocycles, clean backbone + sidechain sticks show the full closed ring
            # without a misleading open-ended linear ribbon.
            view.setStyle({}, {"stick": {"radius": 0.16, "colorscheme": "cyanCarbon"}})
            view.addStyle({"atom": ["N", "CA", "C", "O"]}, {"stick": {"radius": 0.21, "colorscheme": "default"}})
        if highlight_resn:
            view.setStyle(
                {"resn": highlight_resn},
                {"stick": {"radius": 0.25, "colorscheme": "orangeCarbon"}},
            )
        if is_cyclic and closure_pts is not None:
            p1, p2 = closure_pts
            view.addCylinder({
                "start": {"x": p1[0], "y": p1[1], "z": p1[2]},
                "end": {"x": p2[0], "y": p2[1], "z": p2[2]},
                "radius": 0.24,
                "color": "#10b981",
                "fromCap": 1,
                "toCap": 1,
            })
    else:
        view.setStyle({}, {"stick": {"radius": 0.16}})
    view.setBackgroundColor("white")
    view.zoomTo()
    view.zoom(0.84)
    _embed_responsive_3dmol(view, height)


def render_notebook(path: Path) -> None:
    try:
        nb = json.loads(read_text(str(path)))
    except Exception as exc:
        st.error(f"Could not parse notebook JSON: {exc}")
        return
    st.caption("Read-only notebook preview — use the interactive Workbench or Peptide Bench pages to execute live.")
    for cell in nb.get("cells", []):
        source = "".join(cell.get("source", []))
        ctype = cell.get("cell_type")
        if ctype == "markdown":
            st.markdown(source)
        elif ctype == "code":
            st.code(source, language="python")


def parse_prepin_charges(prepin_text: str) -> pd.DataFrame:
    rows = []
    for line in prepin_text.splitlines():
        p = line.split()
        if len(p) >= 10 and p[0].isdigit():
            if p[1].upper().startswith("DUMM"):
                continue
            try:
                rows.append({
                    "Idx": int(p[0]),
                    "Atom": p[1],
                    "AMBER_Type": p[2],
                    "Tree": p[3],
                    "RESP_Charge": float(p[-1]),
                })
            except ValueError:
                pass
    return pd.DataFrame(rows)


def zip_directory_bytes(directory: Path, max_bytes: int = 40_000_000) -> bytes:
    buf = io.BytesIO()
    total = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(directory.rglob("*")):
            if not p.is_file():
                continue
            sz = p.stat().st_size
            if total + sz > max_bytes:
                continue
            total += sz
            zf.write(p, arcname=str(p.relative_to(directory)))
    return buf.getvalue()


def evaluate_published_gates(tdir: Path, validation: dict, manifest: dict) -> list[tuple[str, bool | None, str]]:
    """Evaluate honest, hard-gated validation status (including legacy schema v1 audits)."""
    gates: list[tuple[str, bool | None, str]] = []
    cfg = manifest.get("config", {})
    exp_charge = validation.get("expected_charge", cfg.get("charge", 0))
    exp_chir = validation.get("expected_chirality", cfg.get("chirality"))

    gates.append(("Rosetta loads params", bool(validation.get("rosetta_loads")), "PyRosetta type lookup"))
    gates.append((
        f"Prepin charge matches target ({int(exp_charge or 0):+d})",
        bool(validation.get("prepin_charge_ok")),
        f"sum={validation.get('prepin_charge_sum', 'n/a')}",
    ))
    gates.append((
        "No duplicate atom names",
        not validation.get("params_duplicate_names"),
        str(validation.get("params_duplicate_names", [])),
    ))

    if "passed" in validation:
        gates.append(("All v2 hard gates passed", bool(validation.get("passed")), ", ".join(validation.get("hard_failures", [])) or "ok"))
        gates.append(("Atom-name sets equal", bool(validation.get("atom_sets_equal")), "params == prepin"))
        gates.append(("PyRosetta linear + cyclic integration", bool(validation.get("rosetta_integration_ok")), str(validation.get("rosetta_integration_issues", []))))
        leap = validation.get("amber_tleap", {})
        if leap.get("tleap_checked"):
            gates.append((
                "Amber tleap + ff14SB non-overwrite",
                bool(leap.get("tleap_ok")),
                f"err={leap.get('tleap_errors')} warn={leap.get('tleap_warnings')} ff14SB_intact={leap.get('ff14sb_canonical_unmodified')}",
            ))
    else:
        params_file = tdir / f"{tdir.name}.params"
        sdf_file = tdir / f"{tdir.name}.sdf"
        if params_file.exists() and sdf_file.exists():
            try:
                import audit_params_chemistry as apc
                rep = apc.audit_and_fix_params(
                    params_file, sdf_file,
                    expected_chirality=exp_chir if exp_chir in ("L", "D") else None,
                    expected_charge=int(exp_charge or 0),
                    apply_fixes=False,
                )
                gates.append((
                    "Live chemistry & ICOOR audit",
                    bool(rep["ok"]),
                    "; ".join(rep["findings"][:3]) if rep["findings"] else "clean",
                ))
            except Exception as exc:
                gates.append(("Live chemistry & ICOOR audit", None, f"skipped ({exc})"))
        gates.append((
            "Schema v2 full validation",
            False,
            "Legacy v1 bundle — regenerate with hardened pipeline before production use",
        ))
    return gates


def stream_subprocess(cmd: list[str], cwd: Path, log_placeholder, env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run a command with live line-by-line output streaming into a Streamlit placeholder."""
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    run_env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=run_env,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        tail = "\n".join(lines[-45:])
        log_placeholder.code(tail, language="text")
    rc = proc.wait()
    return rc, "\n".join(lines)


def render_workdir_results(workdir: Path, tag: str) -> None:
    """Inspect and display generated artifacts inside a pipeline workdir."""
    proto = workdir / "prototype"
    resp = workdir / "resp"
    qm = workdir / "qm"
    params_p = proto / f"{tag}.params"
    rot_p = proto / f"{tag}_rotamers.pdb"
    sdf_p = proto / f"{tag}.min.poly.sdf"
    if not sdf_p.exists():
        sdf_p = proto / f"{tag}.sdf"
    prepin_p = resp / f"{tag}_amber.prepin"
    amber_frc_p = resp / f"{tag}_amber.frcmod"
    gaff_frc_p = resp / f"{tag}_gaff2.frcmod"
    val_p = workdir / "validation.json"
    conf_csv = resp / "conformer_summary.csv"

    st.markdown(f"### Workdir Results — `{workdir}`")
    zip_data = zip_directory_bytes(workdir)
    st.download_button(
        f"📦 Download {tag} workdir bundle (.zip)",
        data=zip_data,
        file_name=f"{tag}_pipeline_artifacts.zip",
        mime="application/zip",
        key=f"wd-zip-{workdir}-{tag}",
    )

    rtabs = st.tabs([
        "Rosetta .params & Audit",
        "AMBER & RESP Charges",
        "Conformers & 3D QM",
        "Validation Gates",
        "Pipeline Log",
    ])

    with rtabs[0]:
        if params_p.exists():
            ptxt = params_p.read_text(encoding="utf-8", errors="replace")
            atom_lines = [l for l in ptxt.splitlines() if l.startswith("ATOM ")]
            chi_lines = [l for l in ptxt.splitlines() if l.startswith("CHI ")]
            prop_lines = [l for l in ptxt.splitlines() if l.startswith("PROPERTIES ")]
            q_sum = sum(float(l.split()[-1]) for l in atom_lines)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Atoms", len(atom_lines))
            c2.metric("CHI dihedrals", len(chi_lines))
            c3.metric("Params charge sum", f"{q_sum:+.4f}")
            c4.metric("PDB_ROTAMERS", "Present" if rot_p.exists() else "None / Parent")
            if prop_lines:
                st.caption("`" + " | ".join(prop_lines) + "`")
            if sdf_p.exists():
                try:
                    import audit_params_chemistry as apc
                    aud = apc.audit_and_fix_params(params_p, sdf_p, apply_fixes=False)
                    if aud["ok"]:
                        st.success("RDKit chemistry & ICOOR audit: PASS")
                    else:
                        st.warning("RDKit chemistry audit findings: " + "; ".join(aud["findings"]))
                except Exception as exc:
                    st.info(f"Chemistry audit skipped: {exc}")
            download_button(params_p, f"Download {params_p.name}", key=f"wd-params-{workdir}")
            if rot_p.exists():
                download_button(rot_p, f"Download {rot_p.name}", key=f"wd-rot-{workdir}")
            st.code(ptxt, language="text", line_numbers=True)
        else:
            st.info(f"No `{tag}.params` generated yet in `{proto}`.")

    with rtabs[1]:
        if prepin_p.exists():
            prepin_txt = prepin_p.read_text(encoding="utf-8", errors="replace")
            qdf = parse_prepin_charges(prepin_txt)
            c1, c2, c3 = st.columns(3)
            c1.metric("Prepin atoms", len(qdf))
            c2.metric("RESP charge sum", f"{qdf['RESP_Charge'].sum():+.4f}" if not qdf.empty else "n/a")
            attn_n = (
                sum(1 for l in amber_frc_p.read_text(errors="replace").splitlines() if "ATTN" in l)
                if amber_frc_p.exists() else 0
            )
            c3.metric("amber.frcmod ATTN lines", attn_n)
            if not qdf.empty:
                st.dataframe(qdf, hide_index=True, use_container_width=True)
            c_dl1, c_dl2, c_dl3 = st.columns(3)
            with c_dl1:
                download_button(prepin_p, f"Download {prepin_p.name}", key=f"wd-prepin-{workdir}")
            with c_dl2:
                if amber_frc_p.exists():
                    download_button(amber_frc_p, f"Download {amber_frc_p.name}", key=f"wd-afrc-{workdir}")
            with c_dl3:
                if gaff_frc_p.exists():
                    download_button(gaff_frc_p, f"Download {gaff_frc_p.name}", key=f"wd-gfrc-{workdir}")
            if amber_frc_p.exists():
                st.markdown("**Filtered `amber.frcmod` (ff14SB-safe)**")
                st.code(amber_frc_p.read_text(encoding="utf-8", errors="replace"), language="text")
        else:
            st.info("No AMBER `.prepin` generated yet (run the `resp` stage).")

    with rtabs[2]:
        if conf_csv.exists():
            cdf = pd.read_csv(conf_csv)
            show = cdf.copy()
            if "Filename" in show:
                show["Filename"] = show["Filename"].astype(str).str.split("/").str[-1]
            st.dataframe(show, hide_index=True, use_container_width=True)
            if {"Rank", "Boltzmann_Probability"}.issubset(cdf.columns):
                st.bar_chart(cdf.sort_values("Rank").set_index("Rank")["Boltzmann_Probability"])
        structs: list[tuple[str, Path, str]] = []
        if qm.is_dir():
            for xyz in sorted(qm.glob("*.opt.xyz")):
                structs.append((f"QM optimized · {xyz.name}", xyz, "xyz"))
        if sdf_p.exists():
            structs.append((f"Prototype · {sdf_p.name}", sdf_p, "sdf"))
        if structs:
            sel = st.selectbox("3D Conformer / Prototype", [s[0] for s in structs], key=f"wd-3d-{workdir}")
            _, spath, sfmt = next(s for s in structs if s[0] == sel)
            render_mol_3d(spath.read_text(encoding="utf-8", errors="replace"), sfmt, height=430)
        else:
            st.info("No 3D structures found yet in workdir.")

    with rtabs[3]:
        if val_p.exists():
            val = json.loads(val_p.read_text(encoding="utf-8"))
            if val.get("passed"):
                st.success("ALL FAIL-CLOSED VALIDATION GATES PASSED — Ready for Publish & PyRosetta/AMBER use!")
            else:
                st.error("VALIDATION FAILED: " + "; ".join(val.get("hard_failures", [])))
            st.json(val, expanded=True)
        else:
            st.info("No `validation.json` yet (run the `validate` stage).")

    with rtabs[4]:
        log_p = workdir / "pipeline.log"
        if log_p.exists():
            st.code(log_p.read_text(encoding="utf-8", errors="replace")[-12000:], language="text")
        else:
            st.info("No `pipeline.log` yet.")


class LocalJobManager:
    """Thread-safe local subprocess runner with full process-group cancellation (`os.killpg`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._procs: dict[str, subprocess.Popen | None] = {}

    def start(
        self,
        step_key: str,
        label: str,
        commands: list[tuple[str, list[str]]],
        cwd: Path,
        meta: dict[str, Any] | None = None,
    ) -> str:
        jid = f"local_{step_key}_{uuid.uuid4().hex[:8]}"
        rec: dict[str, Any] = {
            "job_id": jid,
            "step_key": step_key,
            "label": label,
            "status": "running",
            "current_stage": commands[0][0] if commands else None,
            "stage_statuses": {st_name: "pending" for st_name, _ in commands},
            "started_at": time.time(),
            "finished_at": None,
            "logs": [],
            "error": None,
            "cancelled": False,
            "returncode": None,
            "meta": dict(meta or {}),
        }
        with self._lock:
            self._jobs[jid] = rec

        def _worker() -> None:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            last_rc = 0
            for st_name, cmd in commands:
                with self._lock:
                    if self._jobs[jid]["cancelled"]:
                        self._jobs[jid]["status"] = "cancelled"
                        self._jobs[jid]["finished_at"] = time.time()
                        return
                    self._jobs[jid]["current_stage"] = st_name
                    self._jobs[jid]["stage_statuses"][st_name] = "running"
                    self._jobs[jid]["logs"].append(f"=== [local] starting {st_name} ===")

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                    start_new_session=True,
                )
                with self._lock:
                    self._procs[jid] = proc
                assert proc.stdout is not None
                try:
                    for raw in proc.stdout:
                        with self._lock:
                            self._jobs[jid]["logs"].append(raw.rstrip("\n"))
                            if len(self._jobs[jid]["logs"]) > 3000:
                                self._jobs[jid]["logs"] = self._jobs[jid]["logs"][-2000:]
                finally:
                    proc.stdout.close()
                rc = proc.wait()
                last_rc = rc
                with self._lock:
                    self._procs[jid] = None
                    if self._jobs[jid]["cancelled"]:
                        self._jobs[jid]["stage_statuses"][st_name] = "cancelled"
                        self._jobs[jid]["status"] = "cancelled"
                        self._jobs[jid]["error"] = "Cancelled by user"
                        self._jobs[jid]["finished_at"] = time.time()
                        return
                    self._jobs[jid]["stage_statuses"][st_name] = "done" if rc == 0 else "failed"
                if rc != 0:
                    with self._lock:
                        self._jobs[jid]["status"] = "failed"
                        self._jobs[jid]["returncode"] = rc
                        self._jobs[jid]["error"] = f"Stage '{st_name}' failed (exit {rc})"
                        self._jobs[jid]["finished_at"] = time.time()
                    return

            with self._lock:
                self._jobs[jid]["status"] = "completed"
                self._jobs[jid]["returncode"] = last_rc
                self._jobs[jid]["current_stage"] = None
                self._jobs[jid]["finished_at"] = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return jid

    def get(self, jid: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None:
                return None
            elapsed = (j["finished_at"] or time.time()) - j["started_at"]
            return {
                "job_id": j["job_id"],
                "step_key": j["step_key"],
                "label": j["label"],
                "status": j["status"],
                "current_stage": j["current_stage"],
                "stage_statuses": dict(j["stage_statuses"]),
                "elapsed_s": round(elapsed, 1),
                "log_tail": "\n".join(j["logs"][-120:]),
                "error": j["error"],
                "returncode": j["returncode"],
                "meta": dict(j["meta"]),
            }

    def list_active(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for j in self._jobs.values():
                if j["status"] in ("queued", "running"):
                    out.append({
                        "job_id": j["job_id"],
                        "step_key": j["step_key"],
                        "label": j["label"],
                        "status": j["status"],
                        "current_stage": j["current_stage"],
                        "elapsed_s": round(time.time() - j["started_at"], 1),
                    })
            return out

    def cancel(self, jid: str) -> bool:
        with self._lock:
            j = self._jobs.get(jid)
            if not j or j["status"] not in ("queued", "running"):
                return False
            j["cancelled"] = True
            j["logs"].append("[local] cancellation requested — terminating process group...")
            proc = self._procs.get(jid)
        if proc is not None and proc.poll() is None:
            def _kill_tree(p: subprocess.Popen) -> None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    try:
                        p.terminate()
                    except Exception:
                        pass
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except Exception:
                        try:
                            p.kill()
                        except Exception:
                            pass

            threading.Thread(target=_kill_tree, args=(proc,), daemon=True).start()
        return True


@st.cache_resource
def get_local_job_manager() -> LocalJobManager:
    return LocalJobManager()


LOCAL_JOBS = get_local_job_manager()


def _canonicalize_smiles_safe(smi: str) -> str:
    """Return RDKit isomeric canonical SMILES if RDKit is available, else stripped string."""
    s = (smi or "").strip()
    if not s:
        return ""
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        if m is not None:
            return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    except Exception:
        pass
    return s


def find_cached_qm_resp_by_smiles(
    target_smiles: str,
    remote_jobs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Search completed remote jobs, published library, and local workdirs for an exact QM+RESP SMILES match."""
    target_canon = _canonicalize_smiles_safe(target_smiles)
    if not target_canon:
        return None

    # 1. Completed remote worker QM+RESP jobs
    for pj in remote_jobs or []:
        if pj.get("kind") != "pipeline" or pj.get("status") != "completed":
            continue
        if not (pj.get("has_params") and pj.get("has_resp_amber")):
            continue
        csmi = _canonicalize_smiles_safe(pj.get("canonical_smiles") or "")
        if csmi and csmi == target_canon:
            return {
                "kind": "remote",
                "job_id": pj["job_id"],
                "tag": pj["tag"],
                "label": f"Remote QM/RESP Job `{pj['tag']}` (`{pj['job_id']}`)",
            }

    # 2. Published library (params/ncaa/<TAG>/)
    for tdir in ncaa_tags():
        tname = tdir.name
        if not (
            (tdir / f"{tname}.params").exists()
            and (tdir / f"{tname}_amber.prepin").exists()
            and (tdir / f"{tname}_amber.frcmod").exists()
        ):
            continue
        cand_smiles = ""
        for jname in ("preflight.json", "manifest.json"):
            jp = tdir / jname
            if jp.is_file():
                try:
                    jobj = json.loads(jp.read_text(encoding="utf-8"))
                    cand_smiles = jobj.get("canonical_smiles") or (jobj.get("preflight") or {}).get("canonical_smiles") or ""
                    if cand_smiles:
                        break
                except Exception:
                    pass
        if _canonicalize_smiles_safe(cand_smiles) == target_canon:
            return {
                "kind": "published",
                "tag": tname,
                "label": f"Published Library `{tname}` (`params/ncaa/{tname}`)",
            }

    # 3. Completed local QM+RESP workdirs
    for wdir in discover_workdirs():
        wt = wdir.name
        if not (
            (wdir / "prototype" / f"{wt}.params").exists()
            and (wdir / "resp" / f"{wt}_amber.prepin").exists()
            and (wdir / "resp" / f"{wt}_amber.frcmod").exists()
        ):
            continue
        pf_p = wdir / "preflight.json"
        if pf_p.is_file():
            try:
                pf_obj = json.loads(pf_p.read_text(encoding="utf-8"))
                if _canonicalize_smiles_safe(pf_obj.get("canonical_smiles") or "") == target_canon:
                    return {
                        "kind": "local",
                        "workdir": str(wdir),
                        "tag": wt,
                        "label": f"Local QM/RESP Cache `{wt}` (`{wdir}`)",
                    }
            except Exception:
                pass
    return None


def _active_job_state_key(step_key: str) -> str:
    return f"active_job_{step_key}"


STEP_KEY_TO_NAV_PAGE: dict[str, str] = {
    "step1": "1️⃣ Step 1 · Parameterize ncAA",
    "step2": "2️⃣ Step 2 · Build & Close Peptide",
    "step3": "3️⃣ Step 3 · Rigid-Body Docking",
    "step4": "4️⃣ Step 4 · FlexPepDock Refinement",
    "step5": "5️⃣ Step 5 · Explicit TIP3P OpenMM MD",
}


def _mem_get(name: str, default: Any = None) -> Any:
    """Read a non-widget persistent session value (never garbage-collected across page switches)."""
    return st.session_state.get(f"_mem_{name}", default)


def _mem_set(name: str, value: Any) -> Any:
    """Persist a non-widget session value so navigating between steps never loses user inputs."""
    st.session_state[f"_mem_{name}"] = value
    return value


def get_any_active_job() -> tuple[str, str, dict[str, Any]] | None:
    """Return (step_key, nav_page, job_dict) if ANY workflow step currently has an active job."""
    for skey, nav_name in STEP_KEY_TO_NAV_PAGE.items():
        act = st.session_state.get(_active_job_state_key(skey))
        if isinstance(act, dict) and act.get("job_id"):
            return skey, nav_name, act
    return None


def _render_active_job_lock_and_stop(step_key: str, step_title: str) -> None:
    """Lock the rest of the current step's UI while a calculation is actively running."""
    act = st.session_state.get(_active_job_state_key(step_key)) or {}
    jid = act.get("job_id", "")
    st.info(
        f"🔒 **{step_title} inputs & navigation are locked** while `{jid}` is running so parameters "
        f"cannot be accidentally altered mid-calculation. Wait for completion or click **🛑 Stop** above "
        f"to cancel and edit inputs (all your SMILES and workflow settings are preserved)."
    )
    st.stop()


def launch_step_job(
    step_key: str,
    mode: str,
    job_id: str,
    label: str,
    meta: dict[str, Any] | None = None,
) -> None:
    """Register an active async job for a step and immediately rerun so the Stop button renders."""
    st.session_state[_active_job_state_key(step_key)] = {
        "mode": mode,
        "job_id": job_id,
        "label": label,
        "meta": dict(meta or {}),
    }
    st.rerun()


def _format_elapsed(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _compute_job_progress(info: dict[str, Any]) -> tuple[float, str]:
    """Estimate smooth 0.0..1.0 progress + human-readable sub-status from stage map & log tail."""
    st_map = info.get("stage_statuses") or {}
    cur = info.get("current_stage") or ""
    log_tail = info.get("log_tail") or ""
    st_str = info.get("status", "running")

    if st_str == "completed":
        return 1.0, "Completed"
    if st_str == "queued":
        return 0.03, "Queued on compute worker..."

    total = max(1, len(st_map))
    done_n = sum(1 for v in st_map.values() if v == "done")
    sub = 0.0
    detail = f"Stage: {cur}" if cur else "Running..."

    # Fine-grained sub-progress inside long-running stages
    if cur == "qm":
        m_tot = re.search(r"(\d+)\s+conformers", log_tail)
        n_tot = int(m_tot.group(1)) if m_tot else 0
        n_fin = len(re.findall(r"conf\d{4}(?:\.xyz)?:\s+(?:ok|FAILED)", log_tail))
        if n_tot > 0:
            sub = min(0.96, (n_fin + 0.15) / n_tot)
            detail = f"Psi4 QM Opt + ESP · {n_fin}/{n_tot} conformers finished"
        else:
            sub = 0.12
            detail = "Psi4 QM Opt + ESP running..."
    elif cur.startswith("pyrosetta_"):
        matches = re.findall(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]", log_tail)
        if matches:
            i_cur, i_tot = int(matches[-1][0]), max(1, int(matches[-1][1]))
            sub = min(0.95, i_cur / i_tot)
            detail = f"PyRosetta FastRelax · sample {i_cur}/{i_tot}"
        else:
            sub = 0.15
            detail = "Initializing PyRosetta pose & macrocycle closure..."
    elif cur.startswith("dock_") or cur == "flexpepdock_refine":
        matches = re.findall(r"(?:decoy|model|orient|struct|global)\s*[#]?\s*(\d+)\s*/\s*(\d+)", log_tail, flags=re.I)
        if not matches:
            matches = re.findall(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]", log_tail)
        if matches:
            i_cur, i_tot = int(matches[-1][0]), max(1, int(matches[-1][1]))
            sub = min(0.95, i_cur / i_tot)
            detail = f"{cur} · decoy {i_cur}/{i_tot}"
        else:
            sub = 0.20
            detail = f"Running {cur}..."
    elif cur.startswith("openmm_"):
        if "MD complete" in log_tail or "Final MD" in log_tail:
            sub = 0.95
            detail = "Writing final MD complex & trajectory..."
        elif "Minimized energy" in log_tail or "minimiz" in log_tail.lower():
            sub = 0.55
            detail = "Running OpenMM PME/NPT molecular dynamics..."
        elif "tleap" in log_tail.lower():
            sub = 0.25
            detail = "Building AMBER ff14SB + GAFF2 + TIP3P topology (tleap)..."
        else:
            sub = 0.15
            detail = "Preparing explicit-solvent complex..."
    elif cur:
        sub = 0.35

    frac = min(0.98, max(0.04, (done_n + sub) / total))
    return frac, f"{detail} ({int(round(frac * 100))}%)"


def _render_charmm_monitor_body(
    step_key: str,
    on_complete,
    remote_client=None,
) -> bool:
    """Render the compact CHARMM-GUI-style live status card (isolated inside @st.fragment)."""
    skey = _active_job_state_key(step_key)
    act = st.session_state.get(skey)
    if not act:
        return False

    jid = act["job_id"]
    mode = act["mode"]
    label = act.get("label") or jid
    meta = act.get("meta") or {}

    if mode == "remote" and remote_client is None:
        st.warning(
            f"🔄 **Remote Worker Tunnel Disconnected** while tracking `{jid}`.\n\n"
            "Your local `compute_server.py` is **still running this job in the background** with zero lost progress. "
            "Free Pinggy tunnels expire after ~60 min — restart Terminal 2 (`bash cloud_local_split/02_start_tunnel_pinggy.sh`), "
            "paste the new **Worker URL** in the sidebar, and click **🔌 Test / Refresh Worker** to reconnect seamlessly "
            "(or use **Tailscale Funnel** / **Named Cloudflare Tunnel** for a permanent zero-timeout URL)."
        )
        if st.button("Dismiss stale job tracker", key=f"dismiss-disc-{step_key}-{jid}"):
            st.session_state.pop(skey, None)
            st.rerun(scope="app")
        return True

    try:
        info = remote_client.get_job(jid) if mode == "remote" else LOCAL_JOBS.get(jid)
    except Exception as exc:
        st.warning(
            f"🔄 **Temporary connection issue querying `{jid}`:** {exc}\n\n"
            "Will retry automatically every 2s. If your free Pinggy tunnel expired after 60 min, "
            "restart Terminal 2 and paste the new **Worker URL** in the sidebar to resume watching the same running job."
        )
        if st.button("Dismiss stale job tracker", key=f"dismiss-{step_key}-{jid}"):
            st.session_state.pop(skey, None)
            st.rerun(scope="app")
        return True

    if info is None:
        st.session_state.pop(skey, None)
        return False

    st_str = info.get("status", "unknown")
    cur = info.get("current_stage")
    elapsed = info.get("elapsed_s", 0.0)
    st_map = info.get("stage_statuses") or {}

    if st_str in ("queued", "running"):
        frac, prog_txt = _compute_job_progress(info)
        with st.container(border=True):
            c_hdr, c_stop = st.columns([4.2, 1.0])
            c_hdr.markdown(
                f'<div class="cg-monitor-head">'
                f'<span>🧬 {html.escape(label)}</span>'
                f'<span class="cg-monitor-meta">Job {html.escape(jid)} · ⏱ {_format_elapsed(elapsed)} · Auto-refreshing</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if c_stop.button("🛑 Stop Job", type="secondary", use_container_width=True, key=f"stop-{step_key}-{jid}"):
                if mode == "remote" and remote_client is not None:
                    try:
                        remote_client.cancel_job(jid)
                    except Exception as exc:
                        st.error(f"Cancel failed: {exc}")
                else:
                    LOCAL_JOBS.cancel(jid)
                st.warning(f"Cancellation sent for `{jid}` — stopping all child processes...")

            st.progress(frac, text=prog_txt)

            if st_map:
                pills_html = []
                for st_name, st_val in st_map.items():
                    if st_val == "done":
                        cls, icon = "cg-done", "✓"
                    elif st_val == "running":
                        cls, icon = "cg-run", "▶"
                    elif st_val in ("failed", "cancelled"):
                        cls, icon = "cg-fail", "✕"
                    else:
                        cls, icon = "cg-pend", "○"
                    pills_html.append(f'<span class="cg-pill {cls}">{icon} {html.escape(str(st_name))}</span>')
                st.markdown(f'<div class="cg-stepper">{"".join(pills_html)}</div>', unsafe_allow_html=True)

            raw_log = info.get("log_tail") or "Waiting for compute worker output..."
            # Fixed-height dark terminal box; CSS column-reverse pins scroll cleanly to latest output
            st.markdown(
                f'<div class="cg-console"><pre>{html.escape(raw_log)}</pre></div>',
                unsafe_allow_html=True,
            )
        return True

    # Terminal state reached: completed / failed / cancelled -> trigger ONE app-wide rerun
    st.session_state.pop(skey, None)
    if st_str == "completed":
        try:
            on_complete(info, meta)
        except Exception as exc:
            st.error(f"Error processing completed job `{jid}`: {exc}")
        st.rerun(scope="app")
    elif st_str == "cancelled":
        st.session_state[f"last_term_msg_{step_key}"] = (
            "warning",
            f"⚠️ Job `{jid}` was stopped by user ({_format_elapsed(elapsed)}).",
            info.get("log_tail") or "",
        )
        st.rerun(scope="app")
    else:
        st.session_state[f"last_term_msg_{step_key}"] = (
            "error",
            f"❌ Job `{jid}` failed ({_format_elapsed(elapsed)}): {info.get('error') or 'unknown error'}",
            info.get("log_tail") or "",
        )
        st.rerun(scope="app")
    return False


def render_step_job_monitor(
    step_key: str,
    on_complete,
    remote_client=None,
    poll_interval: float = 2.0,
) -> bool:
    """CHARMM-GUI-style zero-flash live status + progress + Stop button monitor for Steps 1–5.

    Uses `@st.fragment(run_every=poll_interval)` so ONLY the fixed-height log window refreshes
    while the main page stays completely still (no full-page flashing or scroll jumps).
    """
    term_key = f"last_term_msg_{step_key}"
    act = st.session_state.get(_active_job_state_key(step_key))
    if not act:
        msg = st.session_state.pop(term_key, None)
        if msg:
            lvl, txt, log_t = msg
            if lvl == "warning":
                st.warning(txt)
            else:
                st.error(txt)
            if log_t:
                with st.expander("View job log"):
                    st.markdown(
                        f'<div class="cg-console"><pre>{html.escape(log_t)}</pre></div>',
                        unsafe_allow_html=True,
                    )
        return False

    if hasattr(st, "fragment"):
        @st.fragment(run_every=poll_interval)
        def _live_fragment() -> None:
            _render_charmm_monitor_body(step_key, on_complete, remote_client)

        _live_fragment()
        return bool(st.session_state.get(_active_job_state_key(step_key)))

    # Fallback for Streamlit < 1.37
    still_running = _render_charmm_monitor_body(step_key, on_complete, remote_client)
    if still_running:
        time.sleep(poll_interval)
        st.rerun()
    return still_running


def compute_workflow_gates(remote_client=None, remote_jobs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compute strict sequential completion state for Steps 1 -> 5.

    Step 1 requires a COMPLETE QM + RESP ncAA (both Rosetta `.params` AND AMBER `_amber.prepin` + `_amber.frcmod`).
    Each subsequent step requires the preceding step to have completed cleanly.
    """
    rjobs = remote_jobs or []

    # Step 1: completed QM+RESP pipeline job (session or remote) OR explicitly loaded Published QM/RESP ncAA
    step1_done = False
    step1_label = None
    sel_pub = st.session_state.get("step1_loaded_published_tag")
    if sel_pub:
        tdir = ROOT / "params" / "ncaa" / sel_pub
        if (tdir / f"{sel_pub}.params").exists() and (tdir / f"{sel_pub}_amber.prepin").exists() and (tdir / f"{sel_pub}_amber.frcmod").exists():
            step1_done = True
            step1_label = f"Published QM/RESP: {sel_pub}"

    last_rem = st.session_state.get("last_remote_pipeline_job") or {}
    if not step1_done and last_rem.get("status") == "completed":
        rr = last_rem.get("result") or {}
        if rr.get("has_params") and rr.get("has_prepin") and rr.get("has_amber_frcmod"):
            step1_done = True
            step1_label = f"QM/RESP Job: {last_rem.get('tag')} ({last_rem.get('job_id')})"

    if not step1_done:
        for pj in rjobs:
            if pj.get("kind") == "pipeline" and pj.get("status") == "completed" and pj.get("has_params") and pj.get("has_resp_amber"):
                step1_done = True
                step1_label = f"QM/RESP Job: {pj['tag']} ({pj['job_id']})"
                break

    if not step1_done:
        lwd = st.session_state.get("last_workdir")
        ltag = st.session_state.get("last_tag")
        if lwd and ltag:
            wp = Path(lwd).expanduser()
            if (wp / "prototype" / f"{ltag}.params").exists() and (wp / "resp" / f"{ltag}_amber.prepin").exists() and (wp / "resp" / f"{ltag}_amber.frcmod").exists():
                step1_done = True
                step1_label = f"Local QM/RESP: {ltag}"

    # Step 2: completed peptide build/closure benchmark
    step2_done = False
    if step1_done:
        if (st.session_state.get("bench_result") or {}).get("ok"):
            step2_done = True
        elif any(j.get("kind") == "bench" and j.get("status") == "completed" for j in rjobs):
            step2_done = True

    # Step 3: completed rigid-body docking
    step3_done = False
    if step2_done:
        if (st.session_state.get("dock_result") or {}).get("ok"):
            step3_done = True
        elif any(j.get("kind") == "dock" and j.get("status") == "completed" for j in rjobs):
            step3_done = True

    # Step 4: completed FlexPepDock refinement
    step4_done = False
    if step3_done:
        if (st.session_state.get("fpd_result") or {}).get("ok"):
            step4_done = True
        elif any(j.get("kind") == "flexpepdock" and j.get("status") == "completed" for j in rjobs):
            step4_done = True

    # Step 5: completed Complex OpenMM MD
    step5_done = False
    if step4_done:
        if (st.session_state.get("complex_md_result") or {}).get("ok"):
            step5_done = True
        elif any(j.get("kind") == "complex_md" and j.get("status") == "completed" for j in rjobs):
            step5_done = True

    return {
        "step1_done": step1_done,
        "step1_label": step1_label,
        "step2_done": step2_done,
        "step3_done": step3_done,
        "step4_done": step4_done,
        "step5_done": step5_done,
    }


def poll_remote_job(client, job_id: str, label: str, poll_interval: float = 1.5) -> dict[str, Any]:
    """Legacy synchronous poller kept for compatibility (all 5 steps now use non-blocking monitor + Stop button)."""
    with st.status(f"{label} (`{job_id}`)", expanded=True) as status:
        stage_box = st.empty()
        log_box = st.empty()
        while True:
            info = client.get_job(job_id)
            st_str = info.get("status", "unknown")
            cur = info.get("current_stage")
            elapsed = info.get("elapsed_s", 0.0)
            st_map = info.get("stage_statuses") or {}
            if st_map:
                badges = " · ".join(f"`{k}`:{v}" for k, v in st_map.items())
                stage_box.markdown(f"**Status:** `{st_str}` · **Stage:** `{cur or '—'}` · **Elapsed:** {elapsed:.1f}s\n\n{badges}")
            if info.get("log_tail"):
                log_box.code(info["log_tail"], language="text")
            if st_str in ("completed", "failed", "cancelled"):
                if st_str == "completed":
                    status.update(label=f"✅ Remote job `{job_id}` completed ({elapsed:.1f}s)", state="complete", expanded=False)
                elif st_str == "cancelled":
                    status.update(label=f"⚠️ Remote job `{job_id}` cancelled", state="error", expanded=True)
                else:
                    status.update(label=f"❌ Remote job `{job_id}` failed: {info.get('error')}", state="error", expanded=True)
                return info
            time.sleep(poll_interval)


def render_remote_pipeline_results(job_info: dict[str, Any], client) -> None:
    """Render full 5-tab pipeline results returned by a remote compute worker."""
    jid = job_info["job_id"]
    res = job_info.get("result") or {}
    tag = res.get("tag") or job_info.get("tag", "X01")

    st.markdown(f"### Remote Job Results — `{jid}` (`{tag}` · status: `{job_info.get('status')}`)")
    if job_info.get("error"):
        st.error(job_info["error"])

    zcol1, zcol2 = st.columns([1.2, 2])
    with zcol1:
        if st.button(f"📦 Fetch Full Artifact Bundle (.zip) for `{jid}`", key=f"rem-zip-btn-{jid}"):
            with st.spinner("Downloading ZIP archive from remote worker..."):
                try:
                    st.session_state[f"rem_zip_{jid}"] = client.download_bundle_zip(jid)
                except Exception as exc:
                    st.error(f"Could not download ZIP: {exc}")
    with zcol2:
        zbytes = st.session_state.get(f"rem_zip_{jid}")
        if zbytes:
            st.download_button(
                f"⬇️ Save {tag}_{jid}.zip ({human_size(len(zbytes))})",
                data=zbytes,
                file_name=f"{tag}_{jid}.zip",
                mime="application/zip",
                key=f"rem-zip-dl-{jid}",
            )

    rtabs = st.tabs([
        "Rosetta .params & Audit",
        "AMBER & RESP Charges",
        "Conformers & 3D QM",
        "Validation Gates",
        "Worker Log",
    ])

    with rtabs[0]:
        ptxt = res.get("params_text")
        if ptxt:
            atom_lines = [l for l in ptxt.splitlines() if l.startswith("ATOM ")]
            chi_lines = [l for l in ptxt.splitlines() if l.startswith("CHI ")]
            prop_lines = [l for l in ptxt.splitlines() if l.startswith("PROPERTIES ")]
            q_sum = sum(float(l.split()[-1]) for l in atom_lines)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Atoms", len(atom_lines))
            c2.metric("CHI dihedrals", len(chi_lines))
            c3.metric("Params charge sum", f"{q_sum:+.4f}")
            c4.metric("PDB_ROTAMERS", "Present" if res.get("has_rotamers") else "None / Parent")
            if prop_lines:
                st.caption("`" + " | ".join(prop_lines) + "`")
            aud = res.get("chemistry_audit")
            if isinstance(aud, dict):
                if aud.get("ok"):
                    st.success("RDKit chemistry & ICOOR audit: PASS")
                else:
                    st.warning("RDKit chemistry audit findings: " + "; ".join(aud.get("findings", [str(aud.get("error", ""))])))
            dc1, dc2 = st.columns(2)
            dc1.download_button(f"Download {tag}.params", data=ptxt.encode("utf-8"), file_name=f"{tag}.params", key=f"rem-dl-prm-{jid}")
            if res.get("rotamers_pdb_text"):
                dc2.download_button(f"Download {tag}_rotamers.pdb", data=res["rotamers_pdb_text"].encode("utf-8"), file_name=f"{tag}_rotamers.pdb", key=f"rem-dl-rot-{jid}")
            st.code(ptxt, language="text", line_numbers=True)
        else:
            st.info("No `.params` produced yet for this job.")

    with rtabs[1]:
        prepin_txt = res.get("prepin_text")
        amber_frc_txt = res.get("amber_frcmod_text")
        gaff_frc_txt = res.get("gaff2_frcmod_text")
        if prepin_txt:
            qdf = parse_prepin_charges(prepin_txt)
            c1, c2, c3 = st.columns(3)
            c1.metric("Prepin atoms", len(qdf))
            c2.metric("RESP charge sum", f"{qdf['RESP_Charge'].sum():+.4f}" if not qdf.empty else "n/a")
            attn_n = sum(1 for l in (amber_frc_txt or "").splitlines() if "ATTN" in l)
            c3.metric("amber.frcmod ATTN lines", attn_n)
            if not qdf.empty:
                st.dataframe(qdf, hide_index=True, use_container_width=True)
            d1, d2, d3 = st.columns(3)
            d1.download_button(f"Download {tag}_amber.prepin", data=prepin_txt.encode("utf-8"), file_name=f"{tag}_amber.prepin", key=f"rem-dl-pre-{jid}")
            if amber_frc_txt:
                d2.download_button(f"Download {tag}_amber.frcmod", data=amber_frc_txt.encode("utf-8"), file_name=f"{tag}_amber.frcmod", key=f"rem-dl-afrc-{jid}")
            if gaff_frc_txt:
                d3.download_button(f"Download {tag}_gaff2.frcmod", data=gaff_frc_txt.encode("utf-8"), file_name=f"{tag}_gaff2.frcmod", key=f"rem-dl-gfrc-{jid}")
            if amber_frc_txt:
                st.markdown("**Filtered `amber.frcmod` (ff14SB-safe)**")
                st.code(amber_frc_txt, language="text")
        else:
            st.info("No AMBER `.prepin` produced yet (run the `resp` stage).")

    with rtabs[2]:
        csv_txt = res.get("conformer_summary_csv")
        if csv_txt:
            cdf = pd.read_csv(io.StringIO(csv_txt))
            show = cdf.copy()
            if "Filename" in show:
                show["Filename"] = show["Filename"].astype(str).str.split("/").str[-1]
            st.dataframe(show, hide_index=True, use_container_width=True)
            if {"Rank", "Boltzmann_Probability"}.issubset(cdf.columns):
                st.bar_chart(cdf.sort_values("Rank").set_index("Rank")["Boltzmann_Probability"])
        structs: list[tuple[str, str, str]] = []
        for fn, xyz_txt in sorted((res.get("qm_xyz_files") or {}).items()):
            if xyz_txt:
                structs.append((f"QM optimized · {fn}", xyz_txt, "xyz"))
        if res.get("min_sdf_text"):
            structs.append((f"Prototype · {tag}.min.poly.sdf", res["min_sdf_text"], "sdf"))
        if structs:
            sel = st.selectbox("3D Conformer / Prototype", [s[0] for s in structs], key=f"rem-3d-{jid}")
            _, sdata, sfmt = next(s for s in structs if s[0] == sel)
            render_mol_3d(sdata, sfmt, height=430)
        else:
            st.info("No 3D structures available yet.")

    with rtabs[3]:
        val = res.get("validation")
        if isinstance(val, dict):
            if val.get("passed"):
                st.success("ALL FAIL-CLOSED VALIDATION GATES PASSED — Ready for PyRosetta & AMBER!")
            else:
                st.error("VALIDATION FAILED: " + "; ".join(val.get("hard_failures", [])))
            st.json(val, expanded=True)
        else:
            st.info("No `validation.json` yet (run the `validate` stage).")

    with rtabs[4]:
        st.code(res.get("pipeline_log_tail") or job_info.get("log_tail") or "(empty)", language="text")


def render_bench_dashboard(
    bres: dict[str, Any],
    pdb_choices: list[tuple[str, str, str]],
    key_prefix: str = "bench",
) -> None:
    """Unified dashboard for PyRosetta linear/cyclic bench results (local OR remote).

    `pdb_choices` is a list of (display_label, filename, pdb_text).
    """
    st.divider()
    st.subheader(f"Results: `{bres['sequence']}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Best ref2015 Score", f"{bres['best_score_reu']:.2f} REU", delta=f"{bres['best_score_reu'] - bres['initial_score_reu']:+.2f} vs start")
    m2.metric("Median / Max", f"{bres['median_score_reu']:.1f} / {bres['max_score_reu']:.1f}")
    m3.metric("Clusters", len(bres["clusters"]))
    m4.metric("PDB Round-Trip", "✅ PASS" if bres["pdb_roundtrip_ok"] else "❌ FAIL")
    if bres["mode"] == "cyclic" and bres.get("cyclic_bond_C_N_A") is not None:
        dist = bres["cyclic_bond_C_N_A"]
        m5.metric("Cyclic C–N Bond", f"{dist:.3f} Å", delta="closed" if dist < 1.55 else "open!")
    else:
        m5.metric("Runtime", f"{bres['elapsed_s']} s")

    if bres["mode"] == "cyclic" and bres.get("cyclic_closure"):
        cc = bres["cyclic_closure"]
        st.markdown("**Head-to-Tail Ring Closure Geometry Verification**")
        st.dataframe(
            pd.DataFrame([{
                "C(N)–N(1) Distance (Å)": cc["c_n_dist_A"],
                "CA(N)–C(N)–N(1) (°)": cc["ca_c_n_deg"],
                "C(N)–N(1)–CA(1) (°)": cc["c_n_ca_deg"],
                "Closure ω (°)": cc["closure_omega_deg"],
                "Amide Isomer": cc["closure_isomer"],
                "Status": "✅ CLOSED RING" if cc["ring_closed_ok"] else "❌ OPEN / STRAINED",
            }]),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("**Inserted ncAA Residue Verification (Live from Relaxed Pose)**")
    check_rows = []
    for nc in bres.get("ncaa_checks", []):
        c3 = (nc.get("chirality_3d") or {}).get("chirality", "?")
        declared = "L" if nc["is_l_aa"] else ("D" if nc["is_d_aa"] else "achiral/other")
        mismatch = (c3 in ("L", "D") and declared in ("L", "D") and c3 != declared)
        check_rows.append({
            "Pose Pos": nc["pose_index"],
            "Tag": nc["name3"],
            "Atoms": nc["natoms"],
            "nchi": nc["nchi"],
            "is_aromatic": nc["is_aromatic"],
            "Declared L/D": declared,
            "3D CORN Chirality": f"⚠️ {c3} (MISMATCH!)" if mismatch else f"✅ {c3}",
            "N–CA–C (°)": nc["angle_N_CA_C"],
            "Net Charge": f"{nc['charge_sum']:+.4f}",
        })
    st.dataframe(pd.DataFrame(check_rows), hide_index=True, use_container_width=True)

    amb = bres.get("amber_openmm") or {}
    is_cyc_bench = (bres.get("mode") == "cyclic")
    v_left, v_right = st.columns([1.2, 1])
    with v_left:
        c_title, c_cart = st.columns([1.7, 1])
        c_title.markdown(
            "**Interactive 3D Pose** (ncAA = orange"
            + (", cyclic C–N closure bond = emerald green)" if is_cyc_bench else ")")
        )
        show_cart = c_cart.checkbox("Show ribbon", value=not is_cyc_bench, key=f"{key_prefix}-cart")
        if pdb_choices:
            sel_label = st.selectbox("Structure to display", [c[0] for c in pdb_choices], key=f"{key_prefix}-3d-sel")
            _, sel_fname, sel_txt = next(c for c in pdb_choices if c[0] == sel_label)
            render_mol_3d(
                sel_txt,
                "pdb",
                height=460,
                peptide_style=True,
                highlight_resn=bres["tag"],
                is_cyclic=is_cyc_bench,
                show_cartoon=show_cart,
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(f"Download {sel_fname}", data=sel_txt.encode("utf-8"), file_name=sel_fname, key=f"{key_prefix}-dl-pdb")
            dl2.download_button(
                "Download bench_result.json",
                data=json.dumps(bres, indent=2).encode("utf-8"),
                file_name=f"{bres['tag']}_bench_result.json",
                mime="application/json",
                key=f"{key_prefix}-dl-json",
            )
        else:
            st.info("No PDB structures returned.")

    with v_right:
        btabs = st.tabs(["Weighted ref2015", "Per-Residue", "Decoys & Clusters", "AMBER / OpenMM"])
        with btabs[0]:
            wdf = pd.DataFrame(bres["weighted_terms"])
            if not wdf.empty:
                st.bar_chart(wdf.set_index("term")["weighted_reu"])
                st.dataframe(wdf, hide_index=True, use_container_width=True)
        with btabs[1]:
            st.dataframe(pd.DataFrame(bres["per_residue"]), hide_index=True, use_container_width=True)
        with btabs[2]:
            st.markdown("**Clusters**")
            st.dataframe(pd.DataFrame(bres["clusters"]), hide_index=True, use_container_width=True)
            sdf_scores = pd.DataFrame(bres["sample_scores"])
            st.markdown("**Sample Trajectory Scores**")
            st.bar_chart(sdf_scores.set_index("sample")["score"])
        with btabs[3]:
            if amb and amb.get("ran"):
                if amb.get("tleap_ok") and amb.get("openmm_ok"):
                    st.success(f"tleap + OpenMM GBn2 PASS · Minimized = {amb.get('minimized_kj_mol')} kJ/mol")
                else:
                    st.error(f"AMBER/OpenMM issue: {amb.get('error') or amb.get('openmm_error') or amb.get('openmm_note')}")
                if amb.get("md_trace"):
                    mdf = pd.DataFrame(amb["md_trace"])
                    st.metric("Mean / Max CA-RMSD", f"{amb.get('mean_ca_rmsd_A')} Å / {amb.get('max_ca_rmsd_A')} Å")
                    st.line_chart(mdf.set_index("ps")["ca_rmsd_A"])
                    st.dataframe(mdf, hide_index=True, use_container_width=True)
                if amb.get("tleap_tail"):
                    st.code(amb["tleap_tail"], language="text")
            else:
                st.info("Enable 'Run AMBER tleap + OpenMM GBn2 stability check' above to run implicit-solvent MD validation.")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_rcsb_pdb(pdb_id: str) -> str:
    """Fetch a receptor structure directly from RCSB PDB by 4-character ID."""
    import urllib.request

    pid = pdb_id.strip().upper()
    if not (len(pid) == 4 and pid.isalnum()):
        raise ValueError("PDB ID must be 4 alphanumeric characters (e.g., 1YCR, 1BE9, 1MFG).")
    url = f"https://files.rcsb.org/download/{pid}.pdb"
    req = urllib.request.Request(url, headers={"User-Agent": "Rosetta-ncAA-MD-Streamlit-streamlit/1.0"})
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return resp.read().decode("utf-8", errors="replace")


def render_complex_3d(
    pdb_text: str,
    peptide_chain: str = "P",
    ncaa_tag: str | None = None,
    show_surface: bool = True,
    is_cyclic: bool = False,
    site_residues: list[dict] | None = None,
    height: int = 490,
) -> None:
    """Render centered receptor (cartoon + surface) + peptide (orange sticks) + ncAA (magenta) + site residues (gold) + cyclic closure."""
    try:
        import py3Dmol
    except Exception:
        st.warning("py3Dmol is not available in this environment (`pip install py3Dmol`).")
        return

    disp_pdb, closure_pts = _center_pdb_for_display(
        pdb_text, cyclic_chain=peptide_chain, find_cyclic_bond=is_cyclic
    )
    view = py3Dmol.view(width="100%", height=height)
    view.addModel(disp_pdb, "pdb")
    view.setStyle({"not": {"chain": peptide_chain}}, {"cartoon": {"color": "#2b6cb0", "opacity": 0.92}})
    if show_surface:
        view.addSurface(
            py3Dmol.VDW,
            {"opacity": 0.26, "color": "#cbd5e1"},
            {"not": {"chain": peptide_chain}},
        )
    if site_residues:
        for sr in site_residues:
            ch = sr.get("chain")
            rnum = sr.get("pdb_num")
            rname = sr.get("resname", "")
            if ch and rnum is not None:
                sel = {"chain": ch, "resi": int(rnum)}
                view.addStyle(sel, {"stick": {"radius": 0.24, "colorscheme": "yellowCarbon"}})
                view.addLabel(
                    f"{ch}:{rnum} {rname}".strip(),
                    {
                        "fontSize": 11,
                        "fontColor": "#1e293b",
                        "backgroundColor": "#fef08a",
                        "backgroundOpacity": 0.85,
                        "borderRadius": 4,
                    },
                    {**sel, "atom": "CA"},
                )
    if is_cyclic:
        view.setStyle({"chain": peptide_chain}, {"stick": {"radius": 0.20, "colorscheme": "orangeCarbon"}})
    else:
        view.setStyle(
            {"chain": peptide_chain},
            {"cartoon": {"color": "#ed8936"}, "stick": {"radius": 0.18, "colorscheme": "orangeCarbon"}},
        )
    if ncaa_tag:
        view.setStyle(
            {"chain": peptide_chain, "resn": ncaa_tag},
            {"stick": {"radius": 0.28, "colorscheme": "magentaCarbon"}},
        )
    if is_cyclic and closure_pts is not None:
        p1, p2 = closure_pts
        view.addCylinder({
            "start": {"x": p1[0], "y": p1[1], "z": p1[2]},
            "end": {"x": p2[0], "y": p2[1], "z": p2[2]},
            "radius": 0.26,
            "color": "#10b981",
            "fromCap": 1,
            "toCap": 1,
        })
    view.setBackgroundColor("white")
    view.zoomTo()
    view.zoom(0.84)
    _embed_responsive_3dmol(view, height)


def render_dock_dashboard(
    dres: dict[str, Any],
    pdb_choices: list[tuple[str, str, str]],
    key_prefix: str = "dock",
) -> None:
    """Render unified Docking + FlexPepDock + InterfaceAnalyzerMover results."""
    st.divider()
    st.subheader(f"Step 3 Rigid-Body Docking Results: `{dres['peptide_sequence']}` → `{dres['partners']}`")

    resolved_site = dres.get("resolved_site_residues") or []
    unmatched_site = dres.get("unmatched_site_tokens") or []
    if dres.get("dock_mode") == "site":
        site_txt = (
            ", ".join(f"`{r['chain']}:{r['pdb_num']} ({r['resname']})`" for r in resolved_site)
            if resolved_site else (f"XYZ `{dres.get('site_center')}`" if dres.get("site_center") else "default anchor")
        )
        sd_val = dres.get("best_site_dist_A")
        ca_val = dres.get("best_min_site_ca_dist_A")
        sr_val = dres.get("site_radius_A")
        in_p = dres.get("best_in_pocket")
        min_rd = dres.get("best_min_site_res_dist_A")
        detail = f"**Defined Pocket:** {site_txt}"
        if ca_val is not None and sr_val is not None:
            detail += f" · **Min Site CA–CA Dist:** `{ca_val:.2f} Å` (`SiteConstraint` cutoff `{sr_val:.1f} Å`)"
        elif sd_val is not None and sr_val is not None:
            detail += f" · **Peptide COM → Site Center:** `{sd_val:.2f} Å` (cutoff `{sr_val:.1f} Å`)"
        if min_rd is not None:
            detail += f" · **Min heavy-atom dist to site residues:** `{min_rd:.2f} Å`"
        if in_p is True:
            st.success("✅ **In-Pocket Verified (Rosetta `SiteConstraint` + `DockingProtocol`)** — " + detail)
        elif in_p is False:
            st.warning("⚠️ **Outside Pocket / Low Contact** — " + detail)
        else:
            st.info(detail)
        if unmatched_site:
            st.warning(f"Site residue token(s) not found in receptor PDB numbering: `{unmatched_site}`")
        if dres.get("site_constraints_cst"):
            with st.expander("View Rosetta `site_constraints.cst` used by `ConstraintSetMover`"):
                st.code(dres["site_constraints_cst"], language="text")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Best Interface ΔG", f"{dres['best_dG_separated']:.2f} REU", help="InterfaceAnalyzerMover dG_separated (more negative = stronger predicted binding)")
    m2.metric("Buried Area (ΔSASA)", f"{dres['best_dSASA_int']:.1f} Å²")
    m3.metric("Interface H-bonds", int(dres.get("best_interface_hbonds", 0)))
    m4.metric("Packstat", f"{dres.get('best_packstat', 0.0):.3f}")
    if dres.get("dock_mode") == "site" and (dres.get("best_min_site_ca_dist_A") is not None or dres.get("best_site_dist_A") is not None):
        dist_show = dres.get("best_min_site_ca_dist_A") if dres.get("best_min_site_ca_dist_A") is not None else dres["best_site_dist_A"]
        m5.metric(
            "Min Site CA Dist",
            f"{dist_show:.2f} Å",
            delta="in pocket" if dres.get("best_in_pocket") else "drifted",
        )
    elif dres.get("peptide_topology") == "cyclic" and dres.get("best_cyclic_bond_C_N_A") is not None:
        cd = dres["best_cyclic_bond_C_N_A"]
        m5.metric("Cyclic C–N Bond", f"{cd:.3f} Å", delta="closed" if cd < 1.55 else "open!")
    else:
        m5.metric("Total Score", f"{dres['best_total_score']:.1f} REU")

    v_left, v_right = st.columns([1.2, 1])
    with v_left:
        c_lbl, c_surf = st.columns([1.6, 1])
        lbl_extra = ", pocket site = gold" if resolved_site else ""
        c_lbl.markdown(f"**Interactive 3D Complex** (receptor = blue, peptide = orange, ncAA = magenta{lbl_extra})")
        surf_on = c_surf.checkbox("Receptor surface", value=True, key=f"{key_prefix}-surf")
        if pdb_choices:
            sel_lbl = st.selectbox("Model to inspect", [c[0] for c in pdb_choices], key=f"{key_prefix}-sel")
            _, sel_fn, sel_txt = next(c for c in pdb_choices if c[0] == sel_lbl)
            render_complex_3d(
                sel_txt,
                peptide_chain=dres.get("peptide_chain", "P"),
                ncaa_tag=dres.get("tag"),
                show_surface=surf_on,
                is_cyclic=(dres.get("peptide_topology") == "cyclic"),
                site_residues=resolved_site if dres.get("dock_mode") == "site" else None,
                height=470,
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(f"⬇️ Download {sel_fn}", data=sel_txt.encode("utf-8"), file_name=sel_fn, key=f"{key_prefix}-dl-pdb")
            dl2.download_button(
                "⬇️ Download dock_result.json",
                data=json.dumps(dres, indent=2).encode("utf-8"),
                file_name=f"dock_{dres.get('tag') or 'pep'}_result.json",
                mime="application/json",
                key=f"{key_prefix}-dl-json",
            )
        else:
            st.info("No docked complex PDBs returned.")

    with v_right:
        dtabs = st.tabs(["Ranked Models", "Global Surface Scan", "ncAA Verification"])
        with dtabs[0]:
            mdf = pd.DataFrame(dres.get("models", []))
            if not mdf.empty:
                st.dataframe(mdf, hide_index=True, use_container_width=True)
                if "dG_separated" in mdf and "rank" in mdf:
                    st.bar_chart(mdf.set_index("rank")["dG_separated"])
        with dtabs[1]:
            gdf = pd.DataFrame(dres.get("global_screen", []))
            if not gdf.empty:
                st.caption("Coarse global surface docking scan prior to Top-K FlexPepDock refinement:")
                st.dataframe(gdf, hide_index=True, use_container_width=True)
                if "dG_separated" in gdf and "global_idx" in gdf:
                    st.bar_chart(gdf.set_index("global_idx")["dG_separated"])
            else:
                st.info("Global surface scan runs when Dock Mode = Global Surface Docking.")
        with dtabs[2]:
            checks = dres.get("ncaa_checks") or []
            if checks:
                rows = []
                for nc in checks:
                    c3 = (nc.get("chirality_3d") or {}).get("chirality", "?")
                    decl = "L" if nc["is_l_aa"] else ("D" if nc["is_d_aa"] else "other")
                    rows.append({
                        "Pose Pos": nc["pose_index"],
                        "Tag": nc["name3"],
                        "nchi": nc["nchi"],
                        "is_aromatic": nc["is_aromatic"],
                        "Declared L/D": decl,
                        "3D CORN": c3,
                        "N–CA–C (°)": nc["angle_N_CA_C"],
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            else:
                st.info("No non-canonical residue inspection entries (or canonical-only peptide).")

    st.success(
        "Docked candidate poses are cached in this session — continue to **4️⃣ Step 4 · FlexPepDock Refinement** "
        "in the sidebar to perform high-resolution flexible backbone & interface refinement!"
    )


def render_fpd_dashboard(
    fres: dict[str, Any],
    pdb_choices: list[tuple[str, str, str]],
    key_prefix: str = "fpd",
) -> None:
    """Render dedicated Step 4 FlexPepDock refinement results with Before-vs-After ΔG comparison."""
    st.divider()
    st.subheader(f"Step 4 FlexPepDock Results: `{fres['peptide_sequence']}` → `{fres['partners']}`")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Refined Interface ΔG",
        f"{fres['best_dG_separated']:.2f} REU",
        delta=f"{fres['delta_dG_improvement']:+.2f} vs Step 3",
        delta_color="inverse",
    )
    m2.metric("Buried Area (ΔSASA)", f"{fres['best_dSASA_int']:.1f} Å²", delta=f"{fres['best_dSASA_int'] - fres['initial_dSASA_int']:+.1f} Å²")
    m3.metric("Interface H-bonds", int(fres.get("best_interface_hbonds", 0)))
    m4.metric("Packstat", f"{fres.get('best_packstat', 0.0):.3f}")
    if fres.get("peptide_topology") == "cyclic" and fres.get("best_cyclic_bond_C_N_A") is not None:
        cd = fres["best_cyclic_bond_C_N_A"]
        m5.metric("Cyclic C–N Bond", f"{cd:.3f} Å", delta="closed" if cd < 1.55 else "open!")
    else:
        m5.metric("Total Score", f"{fres['best_total_score']:.1f} REU")

    if fres.get("best_cyclic_closure"):
        cc = fres["best_cyclic_closure"]
        st.dataframe(
            pd.DataFrame([{
                "C(N)–N(1) Distance (Å)": cc["c_n_dist_A"],
                "CA(N)–C(N)–N(1) (°)": cc["ca_c_n_deg"],
                "C(N)–N(1)–CA(1) (°)": cc["c_n_ca_deg"],
                "Closure ω (°)": cc["closure_omega_deg"],
                "Amide Isomer": cc["closure_isomer"],
                "Status": "✅ CLOSED RING" if cc["ring_closed_ok"] else "❌ OPEN / STRAINED",
            }]),
            hide_index=True,
            use_container_width=True,
        )

    v_left, v_right = st.columns([1.2, 1])
    with v_left:
        c_lbl, c_surf = st.columns([1.6, 1])
        c_lbl.markdown("**Interactive 3D Refined Complex** (receptor = blue, peptide = orange, ncAA = magenta)")
        surf_on = c_surf.checkbox("Receptor surface", value=True, key=f"{key_prefix}-surf")
        if pdb_choices:
            sel_lbl = st.selectbox("FlexPepDock model", [c[0] for c in pdb_choices], key=f"{key_prefix}-sel")
            _, sel_fn, sel_txt = next(c for c in pdb_choices if c[0] == sel_lbl)
            render_complex_3d(
                sel_txt,
                peptide_chain=fres.get("peptide_chain", "P"),
                ncaa_tag=fres.get("tag"),
                show_surface=surf_on,
                is_cyclic=(fres.get("peptide_topology") == "cyclic"),
                height=470,
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(f"⬇️ Download {sel_fn}", data=sel_txt.encode("utf-8"), file_name=sel_fn, key=f"{key_prefix}-dl-pdb")
            dl2.download_button(
                "⬇️ Download fpd_result.json",
                data=json.dumps(fres, indent=2).encode("utf-8"),
                file_name=f"fpd_{fres.get('tag') or 'pep'}_result.json",
                mime="application/json",
                key=f"{key_prefix}-dl-json",
            )
    with v_right:
        ftabs = st.tabs(["Refined Decoys", "FlexPepDock Flags", "ncAA Verification"])
        with ftabs[0]:
            mdf = pd.DataFrame(fres.get("models", []))
            if not mdf.empty:
                st.dataframe(mdf, hide_index=True, use_container_width=True)
                if "dG_separated" in mdf and "rank" in mdf:
                    st.bar_chart(mdf.set_index("rank")["dG_separated"])
        with ftabs[1]:
            st.json(fres.get("flags", {}), expanded=True)
        with ftabs[2]:
            checks = fres.get("ncaa_checks") or []
            if checks:
                rows = [
                    {
                        "Pose Pos": nc["pose_index"],
                        "Tag": nc["name3"],
                        "nchi": nc["nchi"],
                        "is_aromatic": nc["is_aromatic"],
                        "3D CORN": (nc.get("chirality_3d") or {}).get("chirality", "?"),
                        "N–CA–C (°)": nc["angle_N_CA_C"],
                    }
                    for nc in checks
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            else:
                st.info("No non-canonical residue entries.")

    st.success(
        "FlexPepDock-refined complex is cached in this session — continue to **5️⃣ Step 5 · Complex OpenMM MD** "
        "to validate binding stability in AMBER `ff14SB + GAFF2 + GBn2`!"
    )


def render_complex_md_dashboard(
    mres: dict[str, Any],
    pdb_choices: list[tuple[str, str, str]],
    ncaa_tag: str | None = None,
    key_prefix: str = "cplxmd",
    standalone_script_text: str | None = None,
    remote_job_id: str | None = None,
    local_out_dir: str | None = None,
) -> None:
    """Render unified Step 5 Canonical AmberTools (TIP3P/GBn2) + OpenMM Complex MD results."""
    st.divider()
    solv = mres.get("solvent_model", "explicit_tip3p")
    solv_lbl = "Explicit TIP3P Water + Na⁺/Cl⁻ + PME/NPT" if solv == "explicit_tip3p" else "Implicit GBn2"
    plat_lbl = mres.get("platform", "CPU")
    p_src = mres.get("amber_param_source", "resp")
    if mres.get("ok") and mres.get("tleap_ok") and mres.get("openmm_ok"):
        speed_txt = f" · {mres['ns_per_day']:.1f} ns/day" if mres.get("ns_per_day") else ""
        wat_txt = f" · {mres.get('n_waters', 0):,} TIP3P waters, {mres.get('n_ions', 0)} ions ({mres.get('n_total_atoms', 0):,} atoms)" if solv == "explicit_tip3p" else ""
        st.success(
            f"AMBER `tleap` + OpenMM ({solv_lbl} · `{plat_lbl}`{speed_txt}) PASSED — "
            f"{mres.get('peptide_topology')} peptide, {mres.get('n_receptor_res')} rec + {mres.get('n_peptide_res')} pep residues, "
            f"{mres.get('md_ps')} ps{wat_txt}"
        )
        if p_src == "am1bcc_fallback":
            st.info(
                "ℹ️ Built fast **AmberTools AM1-BCC** `.prepin`/`.frcmod` automatically because Step 1 ran in Fast (No-QM) mode. "
                "For publication-grade electrostatics, run Step 1 with Psi4 QM + RESP (Stages 0–6)."
            )
    else:
        st.error(f"Complex MD issue: {mres.get('error', 'unknown error')}")
        if mres.get("tleap_tail"):
            st.code(mres["tleap_tail"], language="text")
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Minimized Energy", f"{mres['minimized_kj_mol']:.0f} kJ/mol")
    m2.metric(f"Final {mres.get('temperature_k', 300):.0f} K Energy", f"{mres['final_energy_kj_mol']:.0f} kJ/mol")
    m3.metric("Mean Receptor RMSD", f"{mres['mean_receptor_rmsd_A']:.2f} Å")
    m4.metric("Mean Peptide-in-Pocket RMSD", f"{mres['mean_peptide_pocket_rmsd_A']:.2f} Å", help="Peptide CA-RMSD after superimposing on receptor CA")
    if mres.get("ns_per_day"):
        m5.metric(f"Speed ({plat_lbl})", f"{mres['ns_per_day']:.1f} ns/day", delta=f"max RMSD {mres['max_peptide_pocket_rmsd_A']:.2f} Å")
    else:
        m5.metric("Max Peptide-in-Pocket RMSD", f"{mres['max_peptide_pocket_rmsd_A']:.2f} Å")

    v_left, v_right = st.columns([1.2, 1])
    with v_left:
        c_lbl, c_surf = st.columns([1.6, 1])
        c_lbl.markdown("**Interactive 3D Relaxed Complex** (water/ions stripped for clarity · receptor = blue, peptide = orange, ncAA = magenta)")
        surf_on = c_surf.checkbox("Receptor surface", value=True, key=f"{key_prefix}-surf")
        if pdb_choices:
            sel_lbl = st.selectbox("Snapshot to inspect", [c[0] for c in pdb_choices], key=f"{key_prefix}-sel")
            _, sel_fn, sel_txt = next(c for c in pdb_choices if c[0] == sel_lbl)
            render_complex_3d(
                sel_txt,
                peptide_chain=mres.get("peptide_chain", "P"),
                ncaa_tag=ncaa_tag,
                show_surface=surf_on,
                is_cyclic=(mres.get("peptide_topology") == "cyclic"),
                height=470,
            )
            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(f"⬇️ {sel_fn}", data=sel_txt.encode("utf-8"), file_name=sel_fn, key=f"{key_prefix}-dl-pdb")
            if standalone_script_text:
                dl2.download_button(
                    "⬇️ run_openmm_explicit.py",
                    data=standalone_script_text.encode("utf-8"),
                    file_name="run_openmm_explicit.py",
                    mime="text/x-python",
                    key=f"{key_prefix}-dl-py",
                )
            else:
                dl2.download_button(
                    "⬇️ complex_md_result.json",
                    data=json.dumps(mres, indent=2).encode("utf-8"),
                    file_name="complex_md_result.json",
                    mime="application/json",
                    key=f"{key_prefix}-dl-json",
                )
            # Full Ambertools-OpenMM-MD handoff bundle (complex.prmtop + complex.inpcrd + complex_box.pdb + trajectory.dcd + run_openmm_explicit.py)
            if remote_job_id and REMOTE_CLIENT is not None:
                if dl3.button("📦 Fetch AmberTools-OpenMM Bundle (.zip)", key=f"{key_prefix}-fetch-zip"):
                    with st.spinner("Downloading solvated prmtop/inpcrd/DCD bundle..."):
                        try:
                            st.session_state[f"{key_prefix}_zip_bytes"] = REMOTE_CLIENT.download_bundle_zip(remote_job_id)
                        except Exception as exc:
                            st.error(f"Could not download bundle: {exc}")
                zb = st.session_state.get(f"{key_prefix}_zip_bytes")
                if zb:
                    st.download_button(
                        f"⬇️ Save {remote_job_id}_amber_openmm.zip ({human_size(len(zb))})",
                        data=zb,
                        file_name=f"{remote_job_id}_amber_openmm.zip",
                        mime="application/zip",
                        key=f"{key_prefix}-save-zip",
                    )
            elif local_out_dir and Path(local_out_dir).is_dir():
                zb = zip_directory_bytes(Path(local_out_dir))
                dl3.download_button(
                    "📦 AmberTools-OpenMM Bundle (.zip)",
                    data=zb,
                    file_name="amber_openmm_complex_bundle.zip",
                    mime="application/zip",
                    key=f"{key_prefix}-local-zip",
                )
    with v_right:
        mtabs = st.tabs(["Pocket Stability (RMSD)", "Potential Energy", "tleap Input & Log", "Production Script"])
        trace = mres.get("md_trace") or []
        with mtabs[0]:
            if trace:
                tdf = pd.DataFrame(trace).set_index("ps")
                st.line_chart(tdf[["receptor_ca_rmsd_A", "peptide_pocket_rmsd_A", "peptide_internal_rmsd_A"]])
                st.dataframe(pd.DataFrame(trace), hide_index=True, use_container_width=True)
            else:
                st.info("Energy minimization only (`md_ps = 0`). Increase MD duration to view stability trajectories.")
        with mtabs[1]:
            if trace:
                st.line_chart(pd.DataFrame(trace).set_index("ps")["energy_kj_mol"])
            else:
                st.metric("Minimized Potential Energy", f"{mres['minimized_kj_mol']:.2f} kJ/mol")
        with mtabs[2]:
            if mres.get("tleap_in"):
                st.markdown("**Canonical `tleap_complex.in`:**")
                st.code(mres["tleap_in"], language="text")
            st.markdown("**`tleap` log tail:**")
            st.code(mres.get("tleap_tail") or "(empty)", language="text")
        with mtabs[3]:
            if standalone_script_text:
                st.caption("Standalone production script (`Ambertools-OpenMM-MD` style: PME, NPT MonteCarloBarostat, 10 ns production) — run alongside `complex.prmtop` & `complex.inpcrd` from the ZIP bundle on any GPU.")
                st.code(standalone_script_text, language="python")
            else:
                st.info("Run Step 5 to generate `run_openmm_explicit.py`.")


def _extract_dash_sequence(seq_display: str) -> str:
    """Strip optional `cyclo(...)` wrapper so sequence is dash-separated for Step 2 CLI."""
    s = (seq_display or "").strip()
    if s.lower().startswith("cyclo(") and s.endswith(")"):
        return s[6:-1].strip()
    return s


def _build_extra_ncaa_payload(
    extra_keys: list[str],
    sources: dict[str, dict[str, Any]],
    runtime: dict[str, Any],
    primary_tag: str | None = None,
) -> list[dict[str, Any]]:
    """Build remote worker `extra_ncaa_sources` list from selected UI source keys."""
    out: list[dict[str, Any]] = []
    seen = {primary_tag.upper()} if primary_tag else set()
    pub_tags = set(runtime.get("published_tags") or [])
    for k in extra_keys:
        s = sources.get(k) or {}
        t = (s.get("tag") or "").strip().upper()
        if not t or t in seen:
            continue
        seen.add(t)
        item: dict[str, Any] = {"tag": t}
        if s.get("params_source_job_id") or s.get("source_job_id"):
            item["params_source_job_id"] = s.get("params_source_job_id") or s.get("source_job_id")
        elif s.get("published_tag") and s["published_tag"] in pub_tags:
            item["published_tag"] = s["published_tag"]
        else:
            if s.get("params") and Path(s["params"]).is_file():
                item["params_text"] = Path(s["params"]).read_text(encoding="utf-8", errors="replace")
            if s.get("rotamers") and Path(s["rotamers"]).is_file():
                item["rotamers_text"] = Path(s["rotamers"]).read_text(encoding="utf-8", errors="replace")
            if s.get("prepin") and Path(s["prepin"]).is_file():
                item["prepin_text"] = Path(s["prepin"]).read_text(encoding="utf-8", errors="replace")
            if s.get("frcmod") and Path(s["frcmod"]).is_file():
                item["frcmod_text"] = Path(s["frcmod"]).read_text(encoding="utf-8", errors="replace")
            if s.get("gaff2") and Path(s["gaff2"]).is_file():
                item["gaff2_frcmod_text"] = Path(s["gaff2"]).read_text(encoding="utf-8", errors="replace")
        out.append(item)
    return out


def _append_extra_ncaa_local_flags(
    cmd: list[str],
    extra_keys: list[str],
    sources: dict[str, dict[str, Any]],
    kind: str = "rosetta",
    primary_tag: str | None = None,
) -> None:
    """Append repeatable `--extra-*` flags for local multi-ncAA subprocess execution."""
    seen = {primary_tag.upper()} if primary_tag else set()
    for k in extra_keys:
        s = sources.get(k) or {}
        t = (s.get("tag") or "").strip().upper()
        if not t or t in seen:
            continue
        seen.add(t)
        if kind in ("rosetta", "rosetta_dock"):
            if s.get("params") and Path(s["params"]).is_file():
                cmd += ["--extra-params", f"{t}={s['params']}"]
                if kind == "rosetta_dock":
                    cmd += ["--extra-tag", t]
            if s.get("rotamers") and Path(s["rotamers"]).is_file():
                cmd += ["--extra-rotamers", f"{t}={s['rotamers']}"]
        elif kind == "amber":
            if s.get("prepin") and Path(s["prepin"]).is_file():
                cmd += ["--extra-prepin", str(s["prepin"])]
            if s.get("frcmod") and Path(s["frcmod"]).is_file():
                cmd += ["--extra-frcmod", str(s["frcmod"])]
            if s.get("gaff2") and Path(s["gaff2"]).is_file():
                cmd += ["--extra-gaff2-frcmod", str(s["gaff2"])]


def _render_whole_peptide_decomposer(pep_smiles: str, key_prefix: str = "pepdec") -> dict[str, Any] | None:
    """Decompose a whole cyclic/linear peptide SMILES into monomers, detect all ncAAs & covalent crosslinks.

    Returns the selected unique novel ncAA dict (to feed into Step 1 Preflight + Psi4 QM/RESP), or None.
    """
    if not pep_smiles.strip():
        return None
    try:
        import peptide_smiles_parser as psp
        dec = psp.decompose_peptide_smiles(pep_smiles.strip())
    except Exception as exc:
        st.error(f"Whole-peptide SMILES decomposition failed: {exc}")
        return None

    if not dec.get("ok"):
        st.error(f"Could not parse peptide SMILES: {dec.get('error', 'unknown error')}")
        return None

    topo = dec.get("topology", "linear")
    seq_disp = dec.get("sequence", "")
    seq_dash = _extract_dash_sequence(seq_disp)
    reused = dec.get("reused_published_ncaas") or []
    novels = dec.get("unique_novel_ncaas") or []
    blocks = dec.get("covalent_blocks") or []

    # Fail-closed structure integrity: NEVER strip or omit any residue or covalent block!
    st.session_state["decoded_peptide"] = {
        "input_smiles": pep_smiles.strip(),
        "topology": "cyclic" if topo in ("cyclic", "cyclic_crosslinked") else "linear",
        "raw_topology": topo,
        "sequence_display": seq_disp,
        "sequence_dash": seq_dash,
        "reused_tags": [r["tag"] for r in reused],
        "novel_tags": [n["tag"] for n in novels],
        "all_ncaa_tags": [r["tag"] for r in reused] + [n["tag"] for n in novels],
        "covalent_blocks": blocks,
    }

    st.success(f"**Decoded Peptide:** `{seq_disp}` · Topology: `{topo}` · {dec['n_residues']} residues")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Total Residues", dec["n_residues"])
    mc2.metric("Canonical AAs", dec["n_canonical"])
    mc3.metric("Reused Published QM/RESP", len(reused))
    mc4.metric("Unique Novel ncAAs", len(novels))
    mc5.metric("Covalent Blocks", len(blocks))

    for w in dec.get("warnings") or []:
        st.warning(w)

    if blocks:
        st.warning(
            "**Pep2MARS Covalent Sidechain Crosslink Detected:** "
            + "; ".join(
                f"`{b['block_id']}` ({b['bridge_type']} spanning positions {b['positions']}, charge {b['formal_charge']:+d})"
                for b in blocks
            )
            + ". Standard α-peptide single-residue `.params` cannot parameterize sidechain-crosslinked bridges directly — "
            "parameterize as a bridged residue block or use Rosetta `CYD` for standard disulfide bridges."
        )

    # Compact per-residue table
    res_rows = []
    for r in dec.get("residues", []):
        badge = {
            "canonical": "✅ Canonical",
            "published_ncaa": "📦 Published QM/RESP",
            "novel_ncaa": "🧪 Novel ncAA (needs QM+RESP)",
            "covalent_block": "🔗 Covalent Block",
        }.get(r["status"], r["status"])
        res_rows.append({
            "Pos": r["position"],
            "Tag": r["tag"],
            "Classification": badge,
            "Chirality": r.get("chirality") or "—",
            "Charge": f"{int(r.get('formal_charge') or 0):+d}",
            "Monomer SMILES": r.get("smiles") or "",
        })
    st.dataframe(pd.DataFrame(res_rows), hide_index=True, use_container_width=True)

    # Visual 2D cards for every detected ncAA (reused + novel)
    ncaa_cards = []
    for r in reused:
        ncaa_cards.append((f"📦 {r['tag']} (Published QM/RESP)", r["smiles"], "Ready — no QM needed"))
    for n in novels:
        pf = n.get("preflight") or {}
        ncaa_cards.append((
            f"🧪 {n['tag']} ({n['chirality']}-AA · pos {n['positions']})",
            n["smiles"],
            f"Basis: {pf.get('opt_basis', '3-21G')} // {pf.get('esp_basis', '6-31G*')} · Preflight: {'PASS' if n.get('preflight_ok') else 'CHECK'}",
        ))
    if ncaa_cards:
        cols = st.columns(min(4, len(ncaa_cards)))
        for idx, (title, smi, cap) in enumerate(ncaa_cards):
            with cols[idx % len(cols)]:
                st.markdown(f"**{title}**")
                img_b = render_mol_2d_from_smiles(smi, remove_hs=True)
                if img_b:
                    st.image(img_b, caption=cap)

    # Fast-path unlock if every ncAA is already in the Published QM/RESP library!
    if not novels and reused and not blocks:
        first_pub = reused[0]["tag"]
        st.info(
            f"All non-canonical residues ({', '.join(r['tag'] for r in reused)}) already exist in the validated "
            "**Published QM/RESP Library**! You do not need to re-run Psi4 QM."
        )
        if st.button(
            f"✅ Activate Published `{first_pub}` & Unlock Step 2 with `{seq_disp}`",
            type="primary",
            key=f"{key_prefix}-unlock-pub",
        ):
            st.session_state["step1_loaded_published_tag"] = first_pub
            st.rerun()
        return None

    if novels:
        st.markdown("#### Select a Detected Novel ncAA to Parameterize (Psi4 QM + Multi-Conformer RESP)")
        novel_labels = [
            f"{n['tag']} — pos {n['positions']} ({n['chirality']}-AA, charge {n['formal_charge']:+d}, {(n.get('preflight') or {}).get('formula', '')})"
            for n in novels
        ]
        sel_nl = st.selectbox(
            "Novel ncAA queue (parameterize each unique novel ncAA once; repeated positions reuse the same .params/.prepin)",
            novel_labels,
            key=f"{key_prefix}-novel-sel",
        )
        sel_novel = novels[novel_labels.index(sel_nl)]
        return sel_novel

    return None


NAV_PAGES = [
    "1️⃣ Step 1 · Parameterize ncAA",
    "2️⃣ Step 2 · Build & Close Peptide",
    "3️⃣ Step 3 · Rigid-Body Docking",
    "4️⃣ Step 4 · FlexPepDock Refinement",
    "5️⃣ Step 5 · Complex OpenMM MD",
    "📦 Published ncAA Library",
    "🔬 3D Molecule Viewer",
    "🏠 Overview & Capabilities",
]


def _go_to_page(target_page: str) -> None:
    st.session_state["nav_page"] = target_page


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
ALL_FILES = rel_files()
TAGS = ncaa_tags()

with st.sidebar:
    st.markdown("## 🧬 Rosetta-ncAA-MD-Streamlit")
    st.caption("ncAA QM+RESP · Macrocycles · Docking · FlexPepDock · OpenMM MD")
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = NAV_PAGES[0]
    _ANY_ACTIVE_JOB = get_any_active_job()
    if _ANY_ACTIVE_JOB is not None:
        _act_skey, _act_nav, _act_info = _ANY_ACTIVE_JOB
        st.warning(
            f"🔒 **Active job running:** `{_act_info.get('job_id')}` on **{_act_nav}**. "
            "Navigation is locked until it finishes or is stopped."
        )
        if st.session_state.get("nav_page") != _act_nav:
            st.session_state["nav_page"] = _act_nav
    page = st.radio(
        "Navigate",
        NAV_PAGES,
        key="nav_page",
        label_visibility="collapsed",
        disabled=bool(_ANY_ACTIVE_JOB),
    )
    st.divider()
    with st.expander("⚙️ Local Compute Engine Settings", expanded=False):
        custom_compute_py = st.text_input(
            "Rosetta/Amber Python (optional override)",
            value=st.session_state.get("custom_compute_py", ""),
            placeholder="Auto-detected (e.g. .../envs/rosetta/bin/python)",
            help="Leave blank to auto-detect sys.executable or a local conda `rosetta` env.",
        )
        qm_env_name = st.text_input("Psi4 conda env name", value="ncaa-qm")
        st.session_state["custom_compute_py"] = custom_compute_py

    LOCAL_RUNTIME = detect_runtime(custom_compute_py, qm_env_name)

    with st.expander("🌐 Remote Compute Backend (Split Mode)", expanded=not LOCAL_RUNTIME["full_local"]):
        st.caption(
            "Connect Streamlit Cloud to your Mac/Ubuntu via two terminals "
            "(`compute_server.py` + `ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io`). "
            "See `cloud_local_split/guide/README.md` for full setup & troubleshooting."
        )
        default_url = st.session_state.get("remote_url") or _get_secret_or_env("NCAA_BACKEND_URL")
        default_tok = st.session_state.get("remote_token") or _get_secret_or_env("NCAA_BACKEND_TOKEN")
        remote_url = st.text_input(
            "Worker URL",
            value=default_url,
            placeholder="https://xxxx.trycloudflare.com",
            key="sb-remote-url",
        ).strip()
        remote_token = st.text_input(
            "Bearer Token",
            value=default_tok,
            type="password",
            placeholder="Paste token printed by compute_server.py",
            key="sb-remote-tok",
        ).strip()
        st.session_state["remote_url"] = remote_url
        st.session_state["remote_token"] = remote_token
        if st.button("🔌 Test / Refresh Worker", key="sb-test-remote"):
            probe_remote_worker.clear()

    REMOTE_CLIENT = None
    REMOTE_ERROR = None
    RUNTIME = dict(LOCAL_RUNTIME)
    if remote_url and remote_token:
        remote_caps, remote_err = probe_remote_worker(remote_url, remote_token)
        if remote_caps is not None:
            from remote_client import RemoteWorkerClient
            REMOTE_CLIENT = RemoteWorkerClient(remote_url, remote_token)
            RUNTIME = {
                **LOCAL_RUNTIME,
                **remote_caps,
                "mode": "remote",
                "remote_url": remote_url,
                "can_rdkit": LOCAL_RUNTIME["can_rdkit"] or remote_caps.get("can_rdkit", False),
            }
            st.success(f"Connected to remote worker (`{remote_url}`)")
        else:
            REMOTE_ERROR = remote_err
            st.error(f"Worker connection failed: {remote_err}")

    engine_label = (
        "Remote Worker (Split Mode)"
        if RUNTIME.get("mode") == "remote"
        else ("Full Local" if RUNTIME["full_local"] else ("Hybrid" if RUNTIME["can_pyrosetta"] else "Cloud RDKit"))
    )

    REMOTE_JOBS: list[dict[str, Any]] = []
    if REMOTE_CLIENT is not None:
        try:
            REMOTE_JOBS = REMOTE_CLIENT.list_jobs()
        except Exception:
            REMOTE_JOBS = []

    GATES = compute_workflow_gates(REMOTE_CLIENT, REMOTE_JOBS)

    st.divider()
    st.markdown("**Sequential Workflow Progress**")
    _gate_rows = [
        ("1. QM+RESP ncAA", GATES["step1_done"], True),
        ("2. Build & Close Peptide", GATES["step2_done"], GATES["step1_done"]),
        ("3. Rigid-Body Docking", GATES["step3_done"], GATES["step2_done"]),
        ("4. FlexPepDock Refine", GATES["step4_done"], GATES["step3_done"]),
        ("5. Explicit TIP3P MD", GATES["step5_done"], GATES["step4_done"]),
    ]
    st.markdown(
        "\n".join(
            f"- {'✅' if done else ('🔓' if unlocked else '🔒')} {lbl}"
            for lbl, done, unlocked in _gate_rows
        )
    )

    # Global active jobs monitor with 1-click Stop for any running remote or local job
    running_rem = [j for j in REMOTE_JOBS if j.get("status") in ("queued", "running")]
    running_loc = LOCAL_JOBS.list_active()
    if running_rem or running_loc:
        st.divider()
        st.markdown("**⚡ Active Running Jobs**")
        for rj in running_rem:
            rjid = rj["job_id"]
            st.caption(f"🔄 `{rjid}` · {rj.get('current_stage') or rj['status']} ({rj.get('elapsed_s', 0):.0f}s)")
            if st.button(f"🛑 Stop {rjid}", key=f"sb-stop-rem-{rjid}", use_container_width=True):
                try:
                    REMOTE_CLIENT.cancel_job(rjid)
                    st.warning(f"Stopping `{rjid}`...")
                    time.sleep(0.4)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Stop failed: {exc}")
        for lj in running_loc:
            ljid = lj["job_id"]
            st.caption(f"🔄 `{ljid}` · {lj.get('current_stage') or lj['status']} ({lj.get('elapsed_s', 0):.0f}s)")
            if st.button(f"🛑 Stop {ljid}", key=f"sb-stop-loc-{ljid}", use_container_width=True):
                LOCAL_JOBS.cancel(ljid)
                st.warning(f"Stopping `{ljid}`...")
                time.sleep(0.4)
                st.rerun()

    st.divider()
    st.caption(
        f"**Engine:** {engine_label}\n\n"
        f"**Published QM/RESP sets ({len(TAGS)}):** {', '.join(t.name for t in TAGS) or 'none'}"
    )
    st.markdown(
        '<div style="display:flex;align-items:center;gap:8px;margin-top:6px;padding:6px 8px;'
        'border-radius:6px;background:#ffffff;border:1px solid #e2e8f0;">'
        '<a href="https://github.com/quantaosun" target="_blank">'
        '<img src="https://github.com/quantaosun.png" width="28" height="28" '
        'style="border-radius:50%;display:block;" alt="quantaosun"/></a>'
        '<div style="font-size:0.74rem;line-height:1.28;color:#475569;">'
        '<a href="https://github.com/quantaosun" target="_blank" '
        'style="font-weight:600;color:#0f172a;text-decoration:none;">Sun (@quantaosun)</a><br/>'
        '<span>Structural biology · MD &amp; FEP tools</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Step 1 (Default): Parameterize ncAA (Wijesiri & Brown 2025 QM + RESP Only)
# --------------------------------------------------------------------------- #
if page == "1️⃣ Step 1 · Parameterize ncAA":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Step 1 of 5 · Wijesiri &amp; Brown (2025) One-Time Psi4 QM + Multi-Conformer RESP Parameterization</div>
          <h1>1️⃣ Parameterize Non-Canonical Amino Acid (QM + RESP)</h1>
          <p>Run the complete <b>Ace–ncAA–NMe</b> QM + multi-conformer <b>PyRESP</b> pipeline once to produce
          consistent, validated <b>Rosetta</b> (<code>.params</code> + <code>PDB_ROTAMERS</code>) and
          <b>AMBER ff14SB + GAFF2</b> (<code>_amber.prepin</code> + <code>_amber.frcmod</code> + <code>_gaff2.frcmod</code>)
          files used across Steps 2–5 — or load an already-validated QM/RESP ncAA below to unlock Step 2 immediately.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_runtime_strip(RUNTIME)

    # Monitor any active Step 1 job (with 🛑 Stop / Cancel button)
    def _on_step1_complete(info: dict[str, Any], meta: dict[str, Any]) -> None:
        if meta.get("mode") == "remote":
            st.session_state["last_remote_pipeline_job"] = info
            st.session_state.pop("step1_loaded_published_tag", None)
        else:
            st.session_state["last_workdir"] = meta.get("workdir")
            st.session_state["last_tag"] = meta.get("tag")
            st.session_state.pop("step1_loaded_published_tag", None)

    step1_running = render_step_job_monitor("step1", _on_step1_complete, REMOTE_CLIENT)
    if step1_running:
        _render_active_job_lock_and_stop("step1", "Step 1 (QM + RESP)")

    # Quick-load an already-validated QM/RESP ncAA (calculate RESP once, reuse across Steps 2-5!)
    pub_qm_tags = [
        t.name for t in TAGS
        if (t / f"{t.name}.params").exists()
        and (t / f"{t.name}_amber.prepin").exists()
        and (t / f"{t.name}_amber.frcmod").exists()
    ]
    with st.expander("📦 Already Parameterized? Activate an Existing Validated QM/RESP ncAA (Skip Re-Running QM)", expanded=not GATES["step1_done"]):
        existing_opts: list[tuple[str, dict[str, Any]]] = []
        for pj in REMOTE_JOBS:
            if pj.get("kind") == "pipeline" and pj.get("status") == "completed" and pj.get("has_params") and pj.get("has_resp_amber"):
                existing_opts.append((f"Completed QM/RESP Remote Job: {pj['tag']} ({pj['job_id']})", {"kind": "remote", "job_id": pj["job_id"], "tag": pj["tag"]}))
        for tname in pub_qm_tags:
            existing_opts.append((f"Published QM/RESP Library: {tname} (params/ncaa/{tname})", {"kind": "published", "tag": tname}))
        for wdir in discover_workdirs():
            wt = wdir.name
            if (wdir / "prototype" / f"{wt}.params").exists() and (wdir / "resp" / f"{wt}_amber.prepin").exists() and (wdir / "resp" / f"{wt}_amber.frcmod").exists():
                existing_opts.append((f"Completed Local QM/RESP Workdir: {wt} ({wdir})", {"kind": "local", "workdir": str(wdir), "tag": wt}))
        if existing_opts:
            c_ex1, c_ex2 = st.columns([2.2, 1.0])
            sel_ex_lbl = c_ex1.selectbox("Validated QM/RESP ncAA sets (both Rosetta .params + AMBER RESP .prepin)", [x[0] for x in existing_opts], key="step1-ex-sel")
            sel_ex = next(x[1] for x in existing_opts if x[0] == sel_ex_lbl)
            if c_ex2.button("✅ Use This QM/RESP ncAA & Unlock Step 2", use_container_width=True, key="btn-activate-qm-ncaa"):
                if sel_ex["kind"] == "published":
                    st.session_state["step1_loaded_published_tag"] = sel_ex["tag"]
                elif sel_ex["kind"] == "remote" and REMOTE_CLIENT is not None:
                    st.session_state["last_remote_pipeline_job"] = REMOTE_CLIENT.get_job(sel_ex["job_id"])
                    st.session_state.pop("step1_loaded_published_tag", None)
                elif sel_ex["kind"] == "local":
                    st.session_state["last_workdir"] = sel_ex["workdir"]
                    st.session_state["last_tag"] = sel_ex["tag"]
                    st.session_state.pop("step1_loaded_published_tag", None)
                st.rerun()
        else:
            st.caption("No completed QM/RESP ncAA parameter sets found yet — run the full Psi4 QM + PyRESP pipeline below.")
    if GATES["step1_done"]:
        c_ok1, c_nxt1 = st.columns([2.6, 1.0])
        c_ok1.success(f"✅ **Step 1 Complete** (`{GATES['step1_label']}`) — **Step 2 · Build & Close Peptide** is unlocked!")
        c_nxt1.button(
            "Next: Step 2 →",
            type="primary",
            use_container_width=True,
            key="btn-next-step2-top",
            on_click=_go_to_page,
            args=("2️⃣ Step 2 · Build & Close Peptide",),
        )

    # --- Section 1: Molecule Input & Live Preflight ---
    st.caption(
        "**Capping & RESP convention (Wijesiri & Brown 2025):** Supply a **whole cyclic/linear peptide SMILES**, "
        "**draw a structure in the 2D Ketcher sketcher**, or enter a **single free/protected α-amino acid**. "
        "For every novel ncAA, the pipeline automatically **adds Acetyl (ACE) + N-Methylamide (NME) caps**, "
        "runs MM, conformers, Psi4 QM, and multi-conformer RESP on the **capped Ace–ncAA–NMe dipeptide** "
        "(constraining cap charges), and strips the caps only afterward when generating polymer `.params` and `_amber.prepin`."
    )
    _step1_input_modes = [
        "🧬 Whole Cyclic / Linear Peptide SMILES (Auto-Detect All ncAAs)",
        "✏️ Draw 2D Structure (EPAM Ketcher Sketcher)",
        "🧪 Single ncAA Preset or SMILES",
        "📂 Upload .smi / .smiles / .sdf file",
    ]
    _saved_mode = _mem_get("step1_input_mode", _step1_input_modes[0])
    _mode_idx = _step1_input_modes.index(_saved_mode) if _saved_mode in _step1_input_modes else 0
    input_mode = st.radio(
        "Input method",
        _step1_input_modes,
        index=_mode_idx,
        horizontal=True,
        key="wb-step1-input-mode",
    )
    _mem_set("step1_input_mode", input_mode)
    uploaded_input_path: Path | None = None
    raw_input_str = ""
    res_name = "X01"
    chirality = "L"
    manual_charge = None
    pgs: list[str] = []
    remove_caps = False

    if input_mode.startswith("🧬 Whole"):
        _pep_preset_keys = list(PRESET_WHOLE_PEPTIDES.keys())
        _saved_pep_preset = _mem_get("step1_pep_preset", _pep_preset_keys[1])
        _pep_preset_idx = _pep_preset_keys.index(_saved_pep_preset) if _saved_pep_preset in _pep_preset_keys else 1
        pep_preset = st.selectbox(
            "Load an example cyclic peptide (or choose Custom Whole Peptide SMILES)",
            _pep_preset_keys,
            index=_pep_preset_idx,
            key="wb-pep-preset",
        )
        def_psmi, p_desc = PRESET_WHOLE_PEPTIDES[pep_preset]
        # Only overwrite remembered cyclic peptide SMILES when the user explicitly changes the preset!
        if _mem_get("step1_pep_preset") is None:
            _mem_set("step1_pep_preset", pep_preset)
            _mem_set("step1_pep_smiles", def_psmi)
        elif pep_preset != _mem_get("step1_pep_preset"):
            _mem_set("step1_pep_preset", pep_preset)
            _mem_set("step1_pep_smiles", def_psmi)
            st.session_state["wb-pep-smi"] = def_psmi
        st.session_state.setdefault("wb-pep-smi", _mem_get("step1_pep_smiles", def_psmi))
        st.caption(p_desc)
        pep_smi_in = st.text_area(
            "Whole Linear or Cyclic Peptide SMILES",
            height=80,
            placeholder="Paste full cyclic or linear peptide SMILES here...",
            key="wb-pep-smi",
        )
        _mem_set("step1_pep_smiles", pep_smi_in)
        sel_novel = _render_whole_peptide_decomposer(pep_smi_in, key_prefix="pep-smi")
        if sel_novel is not None:
            c_n1, c_n2 = st.columns([1.3, 1.0])
            with c_n1:
                raw_input_str = st.text_input(
                    "Extracted Novel ncAA SMILES (auto-filled)",
                    value=sel_novel["smiles"],
                    key=f"wb-pep-ncaa-smi-{sel_novel['tag']}",
                ).strip()
                res_name = st.text_input(
                    "3-character Residue Name (IO_STRING)",
                    value=sel_novel["tag"],
                    max_chars=3,
                    key=f"wb-pep-ncaa-tag-{sel_novel['tag']}",
                ).strip().upper()
            with c_n2:
                def_c = sel_novel["chirality"] if sel_novel["chirality"] in ("L", "D") else "detect"
                chirality = st.selectbox(
                    "Target Chirality (auto-detected via 3D CORN)",
                    ["L", "D", "detect"],
                    index=["L", "D", "detect"].index(def_c),
                    key=f"wb-pep-ncaa-ch-{sel_novel['tag']}",
                )
                auto_charge = st.checkbox("Auto-detect formal charge from structure", value=True, key="wb-pep-autochg")
                manual_charge = None if auto_charge else st.number_input("Expected Net Charge", value=int(sel_novel.get("formal_charge") or 0), step=1, key="wb-pep-manchg")
                pgs = []
                remove_caps = False

    elif input_mode.startswith("✏️ Draw"):
        k_c1, k_c2 = st.columns([1.15, 1.35])
        draw_kind = k_c1.radio(
            "What are you drawing?",
            ["Whole Cyclic / Linear Peptide", "Single ncAA Monomer"],
            horizontal=True,
            key="ketcher-draw-kind",
        )
        seed_templates = (
            {
                "Blank canvas": "",
                "Seed: cyclo(3YM-ASN-PRO-ALA-GLY)": PRESET_WHOLE_PEPTIDES["Cyclic pentapeptide with Published 3YM: cyclo(3YM-ASN-PRO-ALA-GLY)"][0],
                "Seed: Multi-ncAA macrocycle": PRESET_WHOLE_PEPTIDES["Multi-ncAA macrocycle (2x 4-IodPhe + D-NapAla): cyclo(ALA-X01-LEU-X01-X02-PRO)"][0],
            }
            if draw_kind.startswith("Whole")
            else {
                "Seed: L-Phenylalanine backbone (edit sidechain)": "N[C@@H](Cc1ccccc1)C(=O)O",
                "Seed: 4-Iodophenylalanine": "N[C@@H](Cc1ccc(I)cc1)C(=O)O",
                "Seed: D-Alanine backbone": "N[C@H](C)C(=O)O",
                "Blank canvas": "",
            }
        )
        seed_choice = k_c2.selectbox("Load starting template into Ketcher", list(seed_templates.keys()), key="ketcher-seed")
        seed_smi = seed_templates[seed_choice]

        drawn_smiles = ""
        try:
            from streamlit_ketcher import st_ketcher
            st.caption("Draw or edit your structure below, then click **Apply** inside Ketcher to sync the SMILES.")
            drawn_smiles = st_ketcher(value=seed_smi, height=460, key=f"ketcher-canvas-{draw_kind}-{seed_choice}") or ""
        except ImportError:
            st.info(
                "**EPAM Ketcher interactive sketcher (`streamlit-ketcher`)** is enabled automatically on Streamlit Cloud "
                "(listed in `requirements.txt`). To enable it in this local environment, run `pip install streamlit-ketcher`, "
                "or paste/edit the SMILES directly below:"
            )
            drawn_smiles = st.text_input("Fallback SMILES editor", value=seed_smi, key="ketcher-fallback-smi").strip()

        if drawn_smiles.strip():
            st.code(drawn_smiles.strip(), language="text")
            if draw_kind.startswith("Whole"):
                sel_novel = _render_whole_peptide_decomposer(drawn_smiles.strip(), key_prefix="ketcher-pep")
                if sel_novel is not None:
                    raw_input_str = sel_novel["smiles"]
                    res_name = st.text_input("3-character Residue Name (IO_STRING)", value=sel_novel["tag"], max_chars=3, key="ketcher-pep-tag").strip().upper()
                    def_c = sel_novel["chirality"] if sel_novel["chirality"] in ("L", "D") else "detect"
                    chirality = st.selectbox("Target Chirality", ["L", "D", "detect"], index=["L", "D", "detect"].index(def_c), key="ketcher-pep-chir")
            else:
                k_m1, k_m2 = st.columns(2)
                with k_m1:
                    raw_input_str = drawn_smiles.strip()
                    res_name = st.text_input("3-character Residue Name (IO_STRING)", value="X01", max_chars=3, key="ketcher-aa-tag").strip().upper()
                with k_m2:
                    chirality = st.selectbox("Target Chirality", ["detect", "L", "D"], index=0, key="ketcher-aa-chir")
                    auto_charge = st.checkbox("Auto-detect formal charge", value=True, key="ketcher-aa-chg")
                    manual_charge = None if auto_charge else st.number_input("Expected Net Charge", value=0, step=1, key="ketcher-aa-mchg")
                    pgs = st.multiselect("Protecting groups to remove", PROTECTING_GROUPS, default=[], key="ketcher-aa-pg")

    elif input_mode.startswith("🧪 Single"):
        _single_keys = list(PRESET_NCAAS.keys())
        _saved_single_preset = _mem_get("step1_single_preset", _single_keys[1])
        _single_idx = _single_keys.index(_saved_single_preset) if _saved_single_preset in _single_keys else 1
        preset_choice = st.selectbox(
            "Load a diverse ncAA example (or choose Custom SMILES)",
            _single_keys,
            index=_single_idx,
            key="wb-single-preset",
        )
        def_name, def_smi, def_chir, def_pg = PRESET_NCAAS[preset_choice]
        if _mem_get("step1_single_preset") is None:
            _mem_set("step1_single_preset", preset_choice)
            _mem_set("step1_single_smiles", def_smi)
            _mem_set("step1_single_name", def_name)
            _mem_set("step1_single_chir", def_chir)
        elif preset_choice != _mem_get("step1_single_preset"):
            _mem_set("step1_single_preset", preset_choice)
            _mem_set("step1_single_smiles", def_smi)
            _mem_set("step1_single_name", def_name)
            _mem_set("step1_single_chir", def_chir)
            st.session_state["wb-single-smi"] = def_smi
            st.session_state["wb-single-name"] = def_name
        st.session_state.setdefault("wb-single-smi", _mem_get("step1_single_smiles", def_smi))
        st.session_state.setdefault("wb-single-name", _mem_get("step1_single_name", def_name))
        c_in1, c_in2 = st.columns([1.45, 1])
        with c_in1:
            smiles_input = st.text_input(
                "Input SMILES (free or protected α-amino acid)",
                key="wb-single-smi",
            )
            res_name = st.text_input(
                "3-character Residue Name (IO_STRING)",
                max_chars=3,
                key="wb-single-name",
            ).strip().upper()
            _mem_set("step1_single_smiles", smiles_input)
            _mem_set("step1_single_name", res_name)
        with c_in2:
            _saved_ch = _mem_get("step1_single_chir", def_chir)
            chirality = st.selectbox(
                "Target Chirality",
                ["L", "D", "detect"],
                index=["L", "D", "detect"].index(_saved_ch if _saved_ch in ("L", "D", "detect") else def_chir),
                key="wb-single-chir",
            )
            _mem_set("step1_single_chir", chirality)
            auto_charge = st.checkbox("Auto-detect formal charge from structure", value=True)
            manual_charge = None if auto_charge else st.number_input("Expected Net Charge", value=0, step=1)
            pgs = st.multiselect("Protecting groups to remove", PROTECTING_GROUPS, default=def_pg)
            remove_caps = st.checkbox(
                "Input is already Ace/NMe-capped (strip old caps before re-capping)",
                value=False,
                help=(
                    "Leave OFF for normal free/protected amino acids. Enable ONLY if your input structure "
                    "already carries ACE/NME caps so Stage 1 strips them before attaching standardized "
                    "Ace–ncAA–NMe caps for QM/RESP (prevents double-capping)."
                ),
            )
        raw_input_str = smiles_input.strip()
    else:
        up = st.file_uploader("Upload amino acid structure (.smi, .smiles, .sdf)", type=["smi", "smiles", "sdf"])
        c_u1, c_u2 = st.columns(2)
        with c_u1:
            res_name = st.text_input("3-character Residue Name (IO_STRING)", value="X01", max_chars=3).strip().upper()
            chirality = st.selectbox("Target Chirality", ["L", "D", "detect"], index=0)
        with c_u2:
            auto_charge = st.checkbox("Auto-detect formal charge from structure", value=True)
            manual_charge = None if auto_charge else st.number_input("Expected Net Charge", value=0, step=1)
            pgs = st.multiselect("Protecting groups to remove", PROTECTING_GROUPS, default=[])
            remove_caps = st.checkbox(
                "Input is already Ace/NMe-capped (strip old caps before re-capping)",
                value=False,
                help=(
                    "Leave OFF for normal free/protected amino acids. Enable ONLY if your uploaded file "
                    "already carries ACE/NME caps so Stage 1 does not double-cap it."
                ),
            )
        raw_input_str = ""
        if up is not None:
            tmp_dir = Path(tempfile.gettempdir()) / "rosetta_local_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            uploaded_input_path = tmp_dir / up.name
            uploaded_input_path.write_bytes(up.getvalue())
            raw_input_str = str(uploaded_input_path)

    rep = None
    if raw_input_str:
        try:
            import preflight
            rep = preflight.run_preflight(
                raw_input=raw_input_str,
                name=res_name or None,
                charge=int(manual_charge) if manual_charge is not None else None,
                chirality=chirality,
                protecting_groups=pgs,
                remove_existing_caps=remove_caps,
                strict_name=True,
            )
        except Exception as exc:
            st.error(f"Preflight failed: {exc}")

    if rep is not None:
        if rep.status == "ready":
            st.success(f"**PREFLIGHT READY** — `{rep.scaffold['scaffold_class']}` · {rep.formula} · MW {rep.molecular_weight} · charge {rep.formal_charge:+d}")
        elif rep.status == "ready_with_warnings":
            st.warning(f"**PREFLIGHT READY WITH WARNINGS** — `{rep.scaffold['scaffold_class']}` · {rep.formula} · MW {rep.molecular_weight} · charge {rep.formal_charge:+d}")
        else:
            st.error(f"**BLOCKED AT PREFLIGHT** — `{rep.scaffold['scaffold_class']}` · {rep.formula} · charge {rep.formal_charge:+d}")

        for err in rep.errors:
            st.error(f"Error: {err}")
        for warn in rep.warnings:
            st.warning(f"Warning: {warn}")

        col_2d, col_tbl = st.columns([0.95, 1.25])
        with col_2d:
            show_h = st.checkbox("Show explicit H in 2D", value=False, key="wb-2d-h")
            img_bytes = render_mol_2d_from_smiles(rep.canonical_smiles, remove_hs=not show_h)
            if img_bytes is not None:
                st.image(img_bytes, caption=f"{res_name or 'ncAA'} · {rep.canonical_smiles}")
        with col_tbl:
            eng = rep.engines
            chem = rep.chemistry
            st.dataframe(
                pd.DataFrame([
                    {"Check": "Scaffold class", "Result": rep.scaffold["scaffold_class"]},
                    {"Check": "Net formal charge", "Result": f"{rep.formal_charge:+d}"},
                    {"Check": "MM force field", "Result": f"{eng['recommended_mm_ff']} (MMFF94s={eng['rdkit_mmff94s']})"},
                    {"Check": "Psi4 QM opt // ESP basis", "Result": f"{eng['recommended_opt_basis']} // {eng['recommended_esp_basis']}"},
                    {"Check": "Predicted Rosetta PROPERTIES", "Result": " ".join(chem["predicted_properties"])},
                    {"Check": "Sidechain rotatable bonds / extra stereocenters", "Result": f"{chem['sidechain_rotatable_bonds']} / {chem['extra_chiral_centers']}"},
                    {"Check": "Rotamer strategy", "Result": chem["rotamer_recommendation"]},
                ]),
                hide_index=True,
                use_container_width=True,
            )

        st.divider()
        st.subheader("🚀 Full QM + Multi-Conformer RESP + Fail-Closed Validation Pipeline")
        eng = rep.engines
        is_remote = (REMOTE_CLIENT is not None and RUNTIME.get("mode") == "remote")
        st.caption(
            "Single authoritative pipeline following Wijesiri & Brown (*Methods Enzymol.* 2025): "
            "Ace–ncAA–NMe capping → MM minimization → conformers & `PDB_ROTAMERS` → Psi4 QM opt + ESP → "
            "cap-constrained multi-conformer **PyRESP** (`_amber.prepin` + ff14SB-safe `_amber.frcmod` + `_gaff2.frcmod`) → "
            "fail-closed PyRosetta + AMBER `tleap` validation. Non-QM shortcuts are disabled so every ncAA is MD-ready."
            + (" **Execution target: Remote Compute Worker.**" if is_remote else "")
        )

        opt_mode_labels = [
            "Fast QM-RESP — GFN2-xTB opt + Psi4 HF/6-31G* SP ESP (~5–10× faster, MD-ready)",
            "Full QM-RESP — Psi4 HF/3-21G opt + Psi4 HF/6-31G* SP ESP (Wijesiri & Brown 2025)",
        ]
        sel_opt_mode = st.radio(
            "QM Geometry Optimization Mode (both modes use exact Psi4 SP ESP + cap-constrained multi-conformer PyRESP)",
            opt_mode_labels,
            index=0,
            key="step1-qm-opt-mode",
        )
        p_opt_method = "xtb" if sel_opt_mode.startswith("Fast QM-RESP") else "psi4"
        if p_opt_method == "xtb":
            st.info(
                "**Fast QM-RESP Element Scope & Method Notice:** "
                "`GFN2-xTB` supports elements `Z = 1–86` (`H–Rn`), and downstream Psi4 single-point ESP supports "
                "`H–Kr` (`Z ≤ 36`, `HF/6-31G*`) plus `I` (`Z = 53`, auto-switched to `def2-SVP`). "
                "Elements outside the Psi4 Bondi VDW table (`H–Kr`, `I`) or transition-metal complexes are **not supported** "
                "and will fail closed. Partial charges still come from exact **Psi4 QM ESP + cap-constrained PyRESP** "
                "(typically within ~0.005–0.015 e of Full QM-RESP, safe for Step 5 OpenMM MD); switch to **Full QM-RESP** "
                "if you require strict 1:1 *ab initio* geometry optimization per Wijesiri & Brown (2025)."
            )

        c_qm1, c_qm2, c_qm3 = st.columns([1.0, 1.0, 1.2])
        p_n_confs = c_qm1.number_input("QM Conformers (`N_CONFS`)", min_value=1, max_value=50, value=6, step=1, help="Recommended: 5–10 conformers for fast, accurate multi-conformer RESP.")
        p_n_resp = c_qm2.number_input("RESP Conformers (`N_RESP`)", min_value=1, max_value=20, value=5, step=1, help="Lowest-energy QM conformers used in Boltzmann-weighted PyRESP.")
        allow_pub = bool(RUNTIME.get("allow_publish", not is_remote))
        preset_options = ["Full QM + RESP + Validate (Stages 0–6)"]
        if allow_pub:
            preset_options.append("Full + Publish to Repo (Stages 0–7)")
        preset_run = c_qm3.selectbox("Pipeline scope", preset_options, index=0)
        selected_stages = ["preflight", "prototype", "minimize", "conformers", "qm", "resp", "validate"]
        if "Stages 0–7" in preset_run:
            selected_stages.append("publish")

        with st.expander("⚙️ Advanced QM, Basis, Parallelism & Rotamer Settings", expanded=False):
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                if is_remote:
                    p_workdir = str(Path.home() / "ncaa_work" / (res_name or "X01"))
                    p_publish = str(ROOT / "params" / "ncaa" / (res_name or "X01"))
                    st.caption(f"Remote worker manages isolated job dirs automatically (`{RUNTIME['remote_url']}`).")
                else:
                    p_workdir = st.text_input("WORKDIR", value=str(Path.home() / "ncaa_work" / (res_name or "X01")))
                    p_publish = st.text_input("PUBLISH_DIR", value=str(ROOT / "params" / "ncaa" / (res_name or "X01")))
                p_parent_aa = st.text_input("PARENT_AA (blank = general-first / none)", value="").strip().upper() or None
                p_use_parent = st.checkbox("USE_PARENT_ROTAMERS", value=bool(p_parent_aa), disabled=p_parent_aa is None)
                p_gen_pdb_rot = st.checkbox("GENERATE_PDB_ROTAMERS (general multi-conformer rotamers)", value=True)
            with col_p2:
                p_opt_basis = st.text_input(
                    "OPT_BASIS (Psi4 Full QM-RESP only)",
                    value=eng["recommended_opt_basis"],
                    disabled=(p_opt_method == "xtb"),
                )
                p_esp_basis = st.text_input("ESP_BASIS (auto from preflight)", value=eng["recommended_esp_basis"])
                p_maxiter = st.number_input("Optimization MAXITER", min_value=50, max_value=500, value=200, step=25)
            with col_p3:
                p_threads = st.number_input("Psi4 THREADS per job", min_value=1, max_value=16, value=2, step=1)
                p_jobs = st.number_input("Concurrent QM JOBS", min_value=1, max_value=8, value=2, step=1)
                p_memory = st.text_input("Psi4 MEMORY per job", value="3 GB")
                p_sync_q = st.checkbox("SYNC_PARAMS_CHARGES (opt-in; off = Rosetta ref2015 scale)", value=False)
                p_force = st.checkbox("FORCE (overwrite cached stages)", value=False)

        # Build exact reproducible CLI args
        base_args = [
            str(SCRIPTS_NCAA / "ncaa_pipeline.py"),
            "--name", res_name or "X01",
            "--input", raw_input_str,
            "--workdir", p_workdir,
            "--publish-dir", p_publish,
            "--chirality", chirality,
            "--charge", str(rep.formal_charge),
            "--n-confs", str(int(p_n_confs)),
            "--n-resp", str(int(p_n_resp)),
            "--threads", str(int(p_threads)),
            "--jobs", str(int(p_jobs)),
            "--memory", p_memory,
            "--opt-method", p_opt_method,
            "--opt-basis", p_opt_basis,
            "--esp-basis", p_esp_basis,
            "--maxiter", str(int(p_maxiter)),
            "--qm-env", qm_env_name,
        ]
        if pgs:
            base_args += ["--protecting-groups", *pgs]
        if remove_caps:
            base_args.append("--remove-existing-caps")
        if p_parent_aa:
            base_args += ["--parent-aa", p_parent_aa]
            if p_use_parent:
                base_args.append("--use-parent-rotamers")
            else:
                base_args.append("--no-parent-rotamers")
        else:
            base_args.append("--no-parent-rotamers")
        if not p_gen_pdb_rot:
            base_args.append("--no-pdb-rotamers")
        if p_sync_q:
            base_args.append("--sync-params-charges")
        if p_force:
            base_args.append("--force")

        missing_reqs = []
        if not RUNTIME["can_prototype"]:
            missing_reqs.append("ncaa_workflow + Rosetta molfile_to_params_polymer.py")
        if not RUNTIME["can_qm"]:
            missing_reqs.append(f"Psi4 ({qm_env_name} conda env)")
        if not RUNTIME["can_resp"]:
            missing_reqs.append("AmberTools (antechamber, parmchk2, prepgen, tleap, py_resp.py)")
        if not RUNTIME["can_pyrosetta"]:
            missing_reqs.append("PyRosetta")

        cli_preview = (
            f"python scripts/ncaa/ncaa_pipeline.py run \\\n  "
            + " ".join(shlex.quote(a) for a in base_args[1:])
        )

        if missing_reqs:
            st.warning(
                "Full-stack conda engines required for QM + RESP parameterization are not installed in this runtime "
                f"(missing: **{', '.join(missing_reqs)}**)."
            )
            st.info(
                "**Split Mode (Recommended on Streamlit Cloud):** Run the compute worker + SSH tunnel on your "
                "Mac/Ubuntu and connect it in the sidebar under **🌐 Remote Compute Backend (Split Mode)** "
                "(full guide in `cloud_local_split/guide/README.md`):\n"
                "```bash\n"
                "# Terminal 1 (on your Mac/Ubuntu in the rosetta conda env):\n"
                "bash cloud_local_split/01_start_worker.sh\n\n"
                "# Terminal 2 (zero-install SSH tunnel over port 443):\n"
                "bash cloud_local_split/02_start_tunnel_pinggy.sh\n"
                "```"
            )
            sh_script = (
                "#!/usr/bin/env bash\nset -euo pipefail\n\n"
                f"# Generated by Rosetta-ncAA-MD-Streamlit Workbench for {res_name or 'X01'}\n"
                + "\n".join(
                    f"python scripts/ncaa/ncaa_pipeline.py --stage {st_name} "
                    + " ".join(shlex.quote(a) for a in base_args[1:])
                    for st_name in selected_stages
                )
                + "\n"
            )
            with st.expander("Or download standalone CLI script"):
                st.code(sh_script, language="bash")
                st.download_button(
                    f"⬇️ Download run_{res_name or 'X01'}.sh",
                    data=sh_script.encode("utf-8"),
                    file_name=f"run_{res_name or 'X01'}.sh",
                    mime="text/x-sh",
                )
        elif is_remote:
            _qm_cache_hit = find_cached_qm_resp_by_smiles(rep.canonical_smiles, REMOTE_JOBS) if (rep and rep.canonical_smiles) else None
            if _qm_cache_hit is not None:
                c_ch1, c_ch2 = st.columns([2.2, 1.1])
                c_ch1.success(
                    f"♻️ **Cached QM+RESP parameters already exist for this exact residue!** "
                    f"Matched {_qm_cache_hit['label']} by canonical SMILES — no need to re-run expensive Psi4 QM."
                )
                if c_ch2.button("♻️ Reuse Cached QM+RESP & Unlock Step 2", type="primary", use_container_width=True, key="btn-reuse-qm-cache-rem"):
                    if _qm_cache_hit["kind"] == "published":
                        st.session_state["step1_loaded_published_tag"] = _qm_cache_hit["tag"]
                    elif _qm_cache_hit["kind"] == "remote" and REMOTE_CLIENT is not None:
                        st.session_state["last_remote_pipeline_job"] = REMOTE_CLIENT.get_job(_qm_cache_hit["job_id"])
                        st.session_state.pop("step1_loaded_published_tag", None)
                    elif _qm_cache_hit["kind"] == "local":
                        st.session_state["last_workdir"] = _qm_cache_hit["workdir"]
                        st.session_state["last_tag"] = _qm_cache_hit["tag"]
                        st.session_state.pop("step1_loaded_published_tag", None)
                    st.rerun()
            if p_opt_method == "xtb":
                st.info(
                    "⚡ **Fast QM-RESP Runtime Notice:** `GFN2-xTB` geometry optimization (~2–5 s/conformer) + "
                    "Psi4 single-point `HF/6-31G*` (or `def2-SVP`) ESP typically takes **~2–8 min** for standard α-ncAAs "
                    "and **~10–25 min** for large non-α heterocyclic linkers. One-time per monomer; reuse across Steps 2–5."
                )
            else:
                st.warning(
                    "⏳ **Full Psi4 QM Runtime Notice:** Multi-conformer *ab initio* `HF/3-21G` optimization + `HF/6-31G*` ESP "
                    "takes **~15–45 min** on a laptop CPU for standard α-ncAAs (30–40 capped atoms) and **several hours (3–6+ h)** "
                    "for large non-α heterocyclic linkers (55–70+ capped atoms). This is a **one-time** calculation per monomer — "
                    "once finished, reuse the saved parameters across Steps 2–5. Keep your machine plugged in and awake."
                )
            b1, b2 = st.columns([1.3, 1])
            run_remote = b1.button(
                f"🚀 Run {'Fast' if p_opt_method == 'xtb' else 'Full'} QM + RESP Pipeline on Remote Worker ({len(selected_stages)} stages)",
                type="primary",
                disabled=(not rep.ok or step1_running),
                key="btn-run-remote-pipe",
            )
            refresh_remote_jobs = b2.button("🔄 Refresh Worker Job History", key="btn-ref-rem-jobs")
            if run_remote:
                payload: dict[str, Any] = {
                    "name": res_name or "X01",
                    "chirality": chirality,
                    "charge": int(rep.formal_charge),
                    "protecting_groups": pgs,
                    "remove_existing_caps": remove_caps,
                    "parent_aa": p_parent_aa,
                    "use_parent_rotamers": p_use_parent,
                    "generate_pdb_rotamers": p_gen_pdb_rot,
                    "n_confs": int(p_n_confs),
                    "n_resp": int(p_n_resp),
                    "threads": int(p_threads),
                    "jobs": int(p_jobs),
                    "memory": p_memory,
                    "opt_method": p_opt_method,
                    "opt_basis": p_opt_basis,
                    "esp_basis": p_esp_basis,
                    "maxiter": int(p_maxiter),
                    "sync_params_charges": p_sync_q,
                    "force": p_force,
                    "stages": selected_stages,
                }
                if uploaded_input_path is not None and uploaded_input_path.is_file():
                    payload["input_filename"] = uploaded_input_path.name
                    payload["input_b64"] = base64.b64encode(uploaded_input_path.read_bytes()).decode("ascii")
                else:
                    payload["smiles"] = raw_input_str
                try:
                    sub = REMOTE_CLIENT.submit_pipeline(payload)
                    launch_step_job(
                        "step1",
                        "remote",
                        sub["job_id"],
                        f"Step 1 QM + RESP Pipeline ({res_name})",
                        meta={"mode": "remote", "tag": res_name},
                    )
                except Exception as exc:
                    st.error(f"Remote pipeline submission failed: {exc}")

            all_rem_jobs = [j for j in REMOTE_JOBS if j.get("kind") == "pipeline"]
            if all_rem_jobs or refresh_remote_jobs:
                if all_rem_jobs:
                    opts = [
                        f"{j['job_id']} · {j['tag']} · {j['status']} · RESP={'✅' if j.get('has_resp_amber') else '❌'} ({j['elapsed_s']}s)"
                        for j in all_rem_jobs
                    ]
                    sel_rem = st.selectbox("Inspect Remote Pipeline Job", opts, key="rem-pipe-hist-sel")
                    sel_jid = all_rem_jobs[opts.index(sel_rem)]["job_id"]
                    if st.button("Load Selected Remote Job", key="btn-load-rem-job"):
                        st.session_state["last_remote_pipeline_job"] = REMOTE_CLIENT.get_job(sel_jid)
                        st.rerun()

            last_rem = st.session_state.get("last_remote_pipeline_job")
            if last_rem:
                st.divider()
                render_remote_pipeline_results(last_rem, REMOTE_CLIENT)
        else:
            _qm_cache_hit = find_cached_qm_resp_by_smiles(rep.canonical_smiles, REMOTE_JOBS) if (rep and rep.canonical_smiles) else None
            if _qm_cache_hit is not None:
                c_ch1, c_ch2 = st.columns([2.2, 1.1])
                c_ch1.success(
                    f"♻️ **Cached QM+RESP parameters already exist for this exact residue!** "
                    f"Matched {_qm_cache_hit['label']} by canonical SMILES — no need to re-run expensive Psi4 QM."
                )
                if c_ch2.button("♻️ Reuse Cached QM+RESP & Unlock Step 2", type="primary", use_container_width=True, key="btn-reuse-qm-cache-loc"):
                    if _qm_cache_hit["kind"] == "published":
                        st.session_state["step1_loaded_published_tag"] = _qm_cache_hit["tag"]
                    elif _qm_cache_hit["kind"] == "remote" and REMOTE_CLIENT is not None:
                        st.session_state["last_remote_pipeline_job"] = REMOTE_CLIENT.get_job(_qm_cache_hit["job_id"])
                        st.session_state.pop("step1_loaded_published_tag", None)
                    elif _qm_cache_hit["kind"] == "local":
                        st.session_state["last_workdir"] = _qm_cache_hit["workdir"]
                        st.session_state["last_tag"] = _qm_cache_hit["tag"]
                        st.session_state.pop("step1_loaded_published_tag", None)
                    st.rerun()
            if p_opt_method == "xtb":
                st.info(
                    "⚡ **Fast QM-RESP Runtime Notice:** `GFN2-xTB` geometry optimization (~2–5 s/conformer) + "
                    "Psi4 single-point `HF/6-31G*` (or `def2-SVP`) ESP typically takes **~2–8 min** for standard α-ncAAs "
                    "and **~10–25 min** for large non-α heterocyclic linkers. One-time per monomer; reuse across Steps 2–5."
                )
            else:
                st.warning(
                    "⏳ **Full Psi4 QM Runtime Notice:** Multi-conformer *ab initio* `HF/3-21G` optimization + `HF/6-31G*` ESP "
                    "takes **~15–45 min** on a laptop CPU for standard α-ncAAs (30–40 capped atoms) and **several hours (3–6+ h)** "
                    "for large non-α heterocyclic linkers (55–70+ capped atoms). This is a **one-time** calculation per monomer — "
                    "once finished, reuse the saved parameters across Steps 2–5. Keep your machine plugged in and awake."
                )
            b1, b2 = st.columns([1.2, 1])
            run_clicked = b1.button(
                f"🚀 Run {'Fast' if p_opt_method == 'xtb' else 'Full'} QM + RESP Pipeline ({len(selected_stages)} stages)",
                type="primary",
                disabled=(not rep.ok or step1_running),
                key="btn-run-full-pipe",
            )
            inspect_clicked = b2.button(
                "📂 Load / Refresh Existing Workdir Results",
                key="btn-inspect-wd",
            )
            with st.expander("Equivalent CLI command"):
                st.code(cli_preview, language="bash")

            if run_clicked:
                cmds = [(st_name, [RUNTIME["compute_python"], *base_args, "--stage", st_name]) for st_name in selected_stages]
                ljid = LOCAL_JOBS.start(
                    "step1",
                    f"Step 1 QM + RESP Pipeline ({res_name})",
                    cmds,
                    ROOT,
                    meta={"mode": "local", "workdir": p_workdir, "tag": res_name or "X01"},
                )
                launch_step_job("step1", "local", ljid, f"Step 1 QM + RESP Pipeline ({res_name})", meta={"mode": "local", "workdir": p_workdir, "tag": res_name or "X01"})
            elif inspect_clicked:
                st.session_state["last_workdir"] = p_workdir
                st.session_state["last_tag"] = res_name or "X01"
                st.rerun()

        if not is_remote:
            wd_path = Path(p_workdir).expanduser()
            if wd_path.is_dir() and ((wd_path / "prototype").is_dir() or (wd_path / "validation.json").exists()):
                st.divider()
                render_workdir_results(wd_path, res_name or "X01")


# --------------------------------------------------------------------------- #
# Step 2: Build & Close Linear / Cyclic Peptide (ncaa_peptide_mac.ipynb)
# --------------------------------------------------------------------------- #
elif page == "2️⃣ Step 2 · Build & Close Peptide":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Step 2 of 5 · Peptide &amp; Head-to-Tail Macrocycle Closure (ncaa_peptide_mac.ipynb)</div>
          <h1>2️⃣ Build &amp; Close Peptide / Macrocycle</h1>
          <p>Insert your parameterized ncAA <code>.params</code> into a linear peptide or head-to-tail
          cyclic macrocycle, tune cyclic ring closure constraints (<code>PeptideCyclizeMover</code> +
          <code>MinMover</code> pre-closure + <code>FastRelax</code>), verify exact ring geometry
          (<code>C–N</code>, angles, <code>ω</code>) &amp; 3D CORN chirality, and optionally check
          stability with AMBER <code>tleap</code> + OpenMM GBn2.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_runtime_strip(RUNTIME)

    # Sequential Step Gate: Step 2 requires completed Step 1 (QM + RESP ncAA)
    if not GATES["step1_done"]:
        st.warning(
            "🔒 **Step 2 is locked until Step 1 finishes.** Complete **1️⃣ Step 1 · Parameterize ncAA** "
            "(full Psi4 QM + multi-conformer RESP, or activate an already-validated Published QM/RESP ncAA in Step 1) "
            "to unlock Step 2."
        )

    def _on_step2_complete(info: dict[str, Any], meta: dict[str, Any]) -> None:
        if meta.get("mode") == "remote":
            rpayload = info.get("result") or {}
            if rpayload.get("bench_result"):
                bres_obj = rpayload["bench_result"]
                pdb_list: list[tuple[str, str, str]] = []
                if rpayload.get("best_pdb_text"):
                    pdb_list.append(("Best relaxed pose (best_pose.pdb)", "best_pose.pdb", rpayload["best_pdb_text"]))
                cl_map = rpayload.get("cluster_pdbs") or {}
                for cl in bres_obj.get("clusters", []):
                    if cl["pdb"] in cl_map and cl_map[cl["pdb"]]:
                        pdb_list.append((
                            f"Cluster {cl['cluster']} ({cl['members']} members, {cl['best_score']:.2f} REU)",
                            cl["pdb"],
                            cl_map[cl["pdb"]],
                        ))
                if rpayload.get("md_final_pdb_text"):
                    pdb_list.append(("OpenMM GBn2 MD Final Frame (md_final.pdb)", "md_final.pdb", rpayload["md_final_pdb_text"]))
                st.session_state["bench_result"] = bres_obj
                st.session_state["bench_pdb_choices"] = pdb_list
                st.session_state["bench_best_pdb_text"] = rpayload.get("best_pdb_text")
                st.session_state["bench_job_id"] = info["job_id"]
                st.session_state["bench_ncaa_meta"] = meta["ncaa_meta"]
        else:
            bench_out = Path(meta["out_dir"])
            res_json = bench_out / "bench_result.json"
            if res_json.is_file():
                bres_obj = json.loads(res_json.read_text(encoding="utf-8"))
                pdb_list = []
                bp = Path(bres_obj["best_pdb"])
                if bp.is_file():
                    pdb_list.append(("Best relaxed pose (best_pose.pdb)", "best_pose.pdb", bp.read_text(encoding="utf-8", errors="replace")))
                for cl in bres_obj.get("clusters", []):
                    cp = bench_out / cl["pdb"]
                    if cp.is_file():
                        pdb_list.append((
                            f"Cluster {cl['cluster']} ({cl['members']} members, {cl['best_score']:.2f} REU)",
                            cl["pdb"],
                            cp.read_text(encoding="utf-8", errors="replace"),
                        ))
                amb_obj = bres_obj.get("amber_openmm") or {}
                if amb_obj.get("md_final_pdb") and Path(amb_obj["md_final_pdb"]).is_file():
                    pdb_list.append((
                        "OpenMM GBn2 MD Final Frame (md_final.pdb)",
                        "md_final.pdb",
                        Path(amb_obj["md_final_pdb"]).read_text(encoding="utf-8", errors="replace"),
                    ))
                st.session_state["bench_result"] = bres_obj
                st.session_state["bench_pdb_choices"] = pdb_list
                st.session_state["bench_best_pdb_text"] = bp.read_text(encoding="utf-8", errors="replace") if bp.is_file() else None
                st.session_state["bench_job_id"] = None
                st.session_state["bench_ncaa_meta"] = meta["ncaa_meta"]

    step2_running = render_step_job_monitor("step2", _on_step2_complete, REMOTE_CLIENT)
    if step2_running:
        _render_active_job_lock_and_stop("step2", "Step 2 (Peptide Build & Closure)")

    # Discover validated QM+RESP ncAA sources only (remote QM+RESP pipeline jobs + published + local QM+RESP workdirs)
    is_remote_bench = (REMOTE_CLIENT is not None and RUNTIME.get("mode") == "remote")
    sources: dict[str, dict[str, Any]] = {}
    if is_remote_bench:
        for rj in REMOTE_JOBS:
            if rj.get("kind") == "pipeline" and rj.get("status") == "completed" and rj.get("has_params") and rj.get("has_resp_amber"):
                sources[f"Step 1 QM/RESP Remote Job: {rj['tag']} ({rj['job_id']})"] = {
                    "tag": rj["tag"],
                    "source_job_id": rj["job_id"],
                    "has_amber": True,
                }
    for tdir in TAGS:
        tag = tdir.name
        sources[f"Published: {tag} (params/ncaa/{tag})"] = {
            "tag": tag,
            "published_tag": tag,
            "params": tdir / f"{tag}.params",
            "rotamers": tdir / f"{tag}_rotamers.pdb" if (tdir / f"{tag}_rotamers.pdb").exists() else None,
            "prepin": tdir / f"{tag}_amber.prepin" if (tdir / f"{tag}_amber.prepin").exists() else None,
            "frcmod": tdir / f"{tag}_amber.frcmod" if (tdir / f"{tag}_amber.frcmod").exists() else None,
        }
    if not is_remote_bench:
        for wdir in discover_workdirs():
            tag = wdir.name
            pp = wdir / "prototype" / f"{tag}.params"
            if not pp.exists():
                cands = list(wdir.glob("*.params"))
                pp = cands[0] if cands else pp
            if pp.exists():
                sources[f"Workdir: {tag} ({wdir})"] = {
                    "tag": tag,
                    "params": pp,
                    "rotamers": wdir / "prototype" / f"{tag}_rotamers.pdb" if (wdir / "prototype" / f"{tag}_rotamers.pdb").exists() else None,
                    "prepin": wdir / "resp" / f"{tag}_amber.prepin" if (wdir / "resp" / f"{tag}_amber.prepin").exists() else None,
                    "frcmod": wdir / "resp" / f"{tag}_amber.frcmod" if (wdir / "resp" / f"{tag}_amber.frcmod").exists() else None,
                }
    sources["Upload custom .params (+ optional rotamers / AMBER files)"] = {"upload": True}

    dec_pep = st.session_state.get("decoded_peptide") or {}
    if dec_pep.get("sequence_dash"):
        st.info(
            f"🧬 **Decoded Peptide from Step 1:** `{dec_pep['sequence_display']}` "
            f"(topology: `{dec_pep['topology']}`, custom monomers: `{', '.join(dec_pep.get('all_ncaa_tags') or []) or 'none'}`)."
        )
        if dec_pep.get("covalent_blocks"):
            st.error(
                "🚫 **Structure Integrity Gate:** Your macrocycle contains an unparameterized covalent crosslink block "
                f"(`{', '.join(b['block_id'] for b in dec_pep['covalent_blocks'])}`). "
                "Step 2 will NOT omit or alter residues — parameterize all residues/blocks in Step 1 first."
            )

    src_keys = list(sources.keys())
    def_src_idx = 0
    dec_tags = dec_pep.get("all_ncaa_tags") or []
    if dec_tags:
        for idx, k in enumerate(src_keys):
            if sources[k].get("tag") == dec_tags[0]:
                def_src_idx = idx
                break
    src_choice = st.selectbox("Select primary ncAA parameter set", src_keys, index=def_src_idx)
    src = sources[src_choice]

    extra_bench_candidates = [k for k in src_keys if k != src_choice and not sources[k].get("upload") and sources[k].get("tag")]
    def_extra_bench = [
        k for k in extra_bench_candidates
        if sources[k].get("tag") in set(dec_tags[1:])
    ]
    extra_bench_keys = st.multiselect(
        "Additional ncAA parameter sets (optional — for multi-ncAA peptides)",
        extra_bench_candidates,
        default=def_extra_bench,
        key="bench-extra-ncaa",
    )

    params_path: Path | None = None
    rotamers_path: Path | None = None
    prepin_path: Path | None = None
    frcmod_path: Path | None = None
    source_job_id: str | None = src.get("source_job_id")
    published_tag: str | None = src.get("published_tag")
    bench_tag = "X01"

    if src.get("upload"):
        up_p = st.file_uploader("Upload Rosetta .params file", type=["params", "txt"], key="bench-up-params")
        u1, u2, u3 = st.columns(3)
        up_rot = u1.file_uploader("Optional _rotamers.pdb", type=["pdb"], key="bench-up-rot")
        up_pre = u2.file_uploader("Optional _amber.prepin", type=["prepin", "prep", "txt"], key="bench-up-pre")
        up_frc = u3.file_uploader("Optional _amber.frcmod", type=["frcmod", "txt"], key="bench-up-frc")
        bench_tag = st.text_input("3-character Residue Tag (must match IO_STRING in .params)", value="X01", max_chars=3).strip().upper()
        if up_p is not None:
            up_dir = Path(tempfile.gettempdir()) / "rosetta_local_bench_uploads" / (bench_tag or "X01")
            up_dir.mkdir(parents=True, exist_ok=True)
            params_path = up_dir / up_p.name
            params_path.write_bytes(up_p.getvalue())
            for ln in up_p.getvalue().decode("utf-8", errors="replace").splitlines():
                if ln.startswith("IO_STRING "):
                    parts = ln.split()
                    if len(parts) >= 2:
                        bench_tag = parts[1].strip().upper()
                    break
            if up_rot is not None:
                rotamers_path = up_dir / up_rot.name
                rotamers_path.write_bytes(up_rot.getvalue())
            if up_pre is not None:
                prepin_path = up_dir / up_pre.name
                prepin_path.write_bytes(up_pre.getvalue())
            if up_frc is not None:
                frcmod_path = up_dir / up_frc.name
                frcmod_path.write_bytes(up_frc.getvalue())
    else:
        bench_tag = src["tag"]
        params_path = src.get("params")
        rotamers_path = src.get("rotamers")
        prepin_path = src.get("prepin")
        frcmod_path = src.get("frcmod")

    b1, b2, b3 = st.columns(3)
    with b1:
        def_topo_idx = 1 if dec_pep.get("topology") == "cyclic" else 0
        bench_mode = st.radio(
            "Peptide Topology",
            ["linear", "cyclic"],
            index=def_topo_idx,
            format_func=lambda m: "Linear Peptide (free termini)" if m == "linear" else "Head-to-Tail Cyclic Macrocycle",
        )
        default_seq = (
            dec_pep["sequence_dash"]
            if dec_pep.get("sequence_dash")
            else (f"ALA-ALA-{bench_tag}-ALA-ALA" if bench_mode == "linear" else f"ALA-GLY-{bench_tag}-GLY-ALA")
        )
        bench_seq = st.text_input(
            "Peptide Sequence (3-letter dash-separated or 1-letter with X)",
            value=default_seq,
            help=f"Use `{bench_tag}` (and any additional ncAA tags or DALA..DVAL) at one or more positions, e.g. ALA-GLY-{bench_tag}-GLY-ALA.",
        )
    with b2:
        bench_samples = st.slider("FastRelax samples (N_SAMPLES)", 1, 100, 10)
        bench_repeats = st.slider("FastRelax repeats per sample", 1, 3, 2)
        bench_cluster_rmsd = st.number_input("Cluster CA-RMSD cutoff (Å)", min_value=0.5, max_value=5.0, value=2.0, step=0.25)
    with b3:
        bench_seed = st.number_input("Random seed", value=42, step=1, key="bench-seed")
        has_amber_files = bool((prepin_path and frcmod_path) or src.get("has_amber"))
        run_amber = st.checkbox(
            "Run AMBER tleap + OpenMM GBn2 stability check",
            value=False,
            disabled=not (has_amber_files and RUNTIME["can_amber_md"]),
            help="Requires _amber.prepin + _amber.frcmod + tleap & OpenMM on the compute engine.",
        )
        md_ps = st.slider("OpenMM GBn2 MD duration (ps; 0 = minimize only)", 0, 50, 5, disabled=not run_amber)

    closure_weight = 5.0
    cyclic_init = "compact_ring"
    allow_cis_omega = False
    if bench_mode == "cyclic":
        with st.expander("🔁 Cyclic Ring-Closure Fine-Tuning Controls", expanded=False):
            cc1, cc2, cc3 = st.columns(3)
            cyclic_init = cc1.selectbox(
                "Initial Torsion Sampling",
                ["compact_ring", "random"],
                format_func=lambda x: "Compact Turn Ring (recommended — lower strain)" if x == "compact_ring" else "Uniform Random (-180..180°)",
                key="bench-cyc-init",
            )
            closure_weight = cc2.slider(
                "Closure Constraint Weight (C–N / angles / ω)",
                min_value=1.0, max_value=15.0, value=5.0, step=1.0,
                help="Weights for atom_pair_constraint, angle_constraint, and dihedral_constraint added by PeptideCyclizeMover.",
                key="bench-cyc-w",
            )
            allow_cis_omega = cc3.checkbox(
                "Allow cis-ω peptide bonds",
                value=False,
                help="Useful for strained 4–6 residue macrocycles or proline-containing rings.",
                key="bench-cyc-cis",
            )

    # Fail-closed structure-integrity gate: verify EVERY custom monomer in bench_seq has loaded QM+RESP params!
    _STD_TOKENS = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "DALA", "DARG", "DASN", "DASP", "DCYS", "DGLN", "DGLU", "DHIS", "DILE",
        "DLEU", "DLYS", "DMET", "DPHE", "DPRO", "DSER", "DTHR", "DTRP", "DTYR", "DVAL",
        "DAL", "DAR", "DAN", "DAS", "DCY", "DGN", "DGL", "DHI", "DIL", "DLE",
        "DLY", "DME", "DPH", "DPR", "DSE", "DTH", "DTR", "DTY", "DVA", "X",
    }
    _loaded_bench_tags = {bench_tag.upper()} if bench_tag else set()
    for _ek in extra_bench_keys:
        if sources.get(_ek, {}).get("tag"):
            _loaded_bench_tags.add(str(sources[_ek]["tag"]).upper())
    _seq_clean = _extract_dash_sequence(bench_seq).upper()
    _missing_seq_tags: list[str] = []
    if any(sep in _seq_clean for sep in ("-", " ", ",", "_")):
        for _tok in re.split(r"[\-\s,_]+", _seq_clean):
            if _tok and len(_tok) > 1 and _tok not in _STD_TOKENS and _tok not in _loaded_bench_tags:
                if _tok not in _missing_seq_tags:
                    _missing_seq_tags.append(_tok)
    if _missing_seq_tags:
        st.error(
            f"🚫 **Structure Integrity Gate — Missing Parameter Set(s): `{', '.join(_missing_seq_tags)}`**\n\n"
            "Every residue and non-α linker in your macrocycle must be parameterized and selected "
            "(never omitted or altered). Go back to **1️⃣ Step 1** to run QM + RESP for "
            f"`{', '.join(_missing_seq_tags)}`, then select them under **Additional ncAA parameter sets** above."
        )

    if not RUNTIME["can_pyrosetta"]:
        st.warning(
            "PyRosetta is not installed in this runtime (expected on pip-only Streamlit Community Cloud). "
            "Connect your Mac/Ubuntu compute worker in the sidebar (**🌐 Remote Compute Backend**) to run live "
            "PyRosetta linear/cyclic benchmarks directly from this Cloud UI:"
        )
        st.code(
            "# Terminal 1 (on your Mac/Ubuntu in the rosetta conda env):\n"
            "bash cloud_local_split/01_start_worker.sh\n\n"
            "# Terminal 2 (zero-install SSH tunnel over port 443 — see cloud_local_split/guide/README.md):\n"
            "bash cloud_local_split/02_start_tunnel_pinggy.sh",
            language="bash",
        )
    elif is_remote_bench:
        can_submit_bench = bool(
            GATES["step1_done"]
            and not step2_running
            and not _missing_seq_tags
            and (source_job_id or published_tag or params_path)
        )
        if st.button(
            f"🧬 Run PyRosetta {bench_mode.capitalize()} Sampling on Remote Worker ({bench_samples} samples)",
            type="primary",
            disabled=not can_submit_bench,
            key="btn-run-bench-remote",
        ):
            payload: dict[str, Any] = {
                "tag": bench_tag,
                "mode": bench_mode,
                "sequence": bench_seq,
                "n_samples": int(bench_samples),
                "relax_repeats": int(bench_repeats),
                "cluster_rmsd": float(bench_cluster_rmsd),
                "closure_weight": float(closure_weight),
                "cyclic_init": cyclic_init,
                "allow_cis_omega": bool(allow_cis_omega),
                "seed": int(bench_seed),
                "run_amber": bool(run_amber),
                "md_ps": float(md_ps),
            }
            if source_job_id:
                payload["source_job_id"] = source_job_id
            elif published_tag and published_tag in (RUNTIME.get("published_tags") or []):
                payload["published_tag"] = published_tag
            elif params_path is not None:
                payload["params_text"] = params_path.read_text(encoding="utf-8", errors="replace")
                if rotamers_path and rotamers_path.is_file():
                    payload["rotamers_text"] = rotamers_path.read_text(encoding="utf-8", errors="replace")
                if prepin_path and prepin_path.is_file():
                    payload["prepin_text"] = prepin_path.read_text(encoding="utf-8", errors="replace")
                if frcmod_path and frcmod_path.is_file():
                    payload["frcmod_text"] = frcmod_path.read_text(encoding="utf-8", errors="replace")
            extra_payload = _build_extra_ncaa_payload(extra_bench_keys, sources, RUNTIME, primary_tag=bench_tag)
            if extra_payload:
                payload["extra_ncaa_sources"] = extra_payload

            try:
                sub = REMOTE_CLIENT.submit_bench(payload)
                launch_step_job(
                    "step2",
                    "remote",
                    sub["job_id"],
                    f"Step 2 PyRosetta {bench_mode} bench ({bench_seq})",
                    meta={
                        "mode": "remote",
                        "ncaa_meta": {
                            "tag": bench_tag,
                            "topology": bench_mode,
                            "source_job_id": source_job_id,
                            "published_tag": published_tag,
                            "extra_tags": [e["tag"] for e in extra_payload],
                        },
                    },
                )
            except Exception as exc:
                st.error(f"Remote bench submission failed: {exc}")
    else:
        if st.button(
            f"🧬 Run PyRosetta {bench_mode.capitalize()} Sampling & Relax ({bench_samples} samples)",
            type="primary",
            disabled=not (GATES["step1_done"] and not step2_running and not _missing_seq_tags and params_path is not None),
            key="btn-run-bench",
        ):
            bench_out = Path(tempfile.mkdtemp(prefix=f"rosetta_bench_{bench_tag}_"))
            cmd = [
                RUNTIME["compute_python"],
                str(SCRIPTS_NCAA / "run_peptide_bench.py"),
                "--params", str(params_path),
                "--tag", bench_tag,
                "--mode", bench_mode,
                "--sequence", bench_seq,
                "--n-samples", str(int(bench_samples)),
                "--relax-repeats", str(int(bench_repeats)),
                "--cluster-rmsd", str(float(bench_cluster_rmsd)),
                "--closure-weight", str(float(closure_weight)),
                "--cyclic-init", cyclic_init,
                "--seed", str(int(bench_seed)),
                "--out-dir", str(bench_out),
            ]
            if allow_cis_omega:
                cmd.append("--allow-cis-omega")
            if rotamers_path:
                cmd += ["--rotamers", str(rotamers_path)]
            _append_extra_ncaa_local_flags(cmd, extra_bench_keys, sources, kind="rosetta", primary_tag=bench_tag)
            if run_amber and prepin_path and frcmod_path:
                cmd += ["--prepin", str(prepin_path), "--frcmod", str(frcmod_path), "--run-amber", "--md-ps", str(float(md_ps))]

            meta = {
                "mode": "local",
                "out_dir": str(bench_out),
                "ncaa_meta": {
                    "tag": bench_tag,
                    "topology": bench_mode,
                    "params_path": str(params_path) if params_path else None,
                    "rotamers_path": str(rotamers_path) if rotamers_path else None,
                    "prepin_path": str(prepin_path) if prepin_path else None,
                    "frcmod_path": str(frcmod_path) if frcmod_path else None,
                    "published_tag": published_tag,
                    "extra_tags": [sources[k]["tag"] for k in extra_bench_keys if sources[k].get("tag")],
                },
            }
            ljid = LOCAL_JOBS.start("step2", f"Step 2 PyRosetta {bench_mode} ({bench_seq})", [("pyrosetta_bench", cmd)], ROOT, meta=meta)
            launch_step_job("step2", "local", ljid, f"Step 2 PyRosetta {bench_mode} ({bench_seq})", meta=meta)

    bres = st.session_state.get("bench_result")
    bpdb = st.session_state.get("bench_pdb_choices") or []
    if bres:
        render_bench_dashboard(bres, bpdb, key_prefix="bench")
        c_n2a, c_n2b = st.columns([2.6, 1.0])
        c_n2a.success("✅ Closed/relaxed peptide cached — ready for **Step 3 · Rigid-Body Docking**.")
        c_n2b.button(
            "Next: Step 3 →",
            type="primary",
            use_container_width=True,
            key="btn-next-step3",
            on_click=_go_to_page,
            args=("3️⃣ Step 3 · Rigid-Body Docking",),
        )


# --------------------------------------------------------------------------- #
# Step 3: Rigid-Body Protein–Peptide Docking (Global / Site-Defined)
# --------------------------------------------------------------------------- #
elif page == "3️⃣ Step 3 · Rigid-Body Docking":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Step 3 of 5 · PyRosetta Workshop #7 Rigid-Body Docking (07.02-Docking-Moves-in-Rosetta)</div>
          <h1>3️⃣ Rigid-Body Protein–Peptide Docking</h1>
          <p>Sample global receptor surface orientations or site-defined pocket placements using
          PyRosetta’s standard docking moves (<code>setup_foldtree</code>,
          <code>RigidBodyPerturbMover</code>, <code>FaDockingSlideIntoContact</code>,
          <code>DockMCMProtocol</code>) and rank poses with <code>InterfaceAnalyzerMover</code>.
          Pass top candidates to <b>Step 4 (FlexPepDock Refinement)</b> for full flexible optimization.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_runtime_strip(RUNTIME)
    is_remote_dock = (REMOTE_CLIENT is not None and RUNTIME.get("mode") == "remote")

    if not GATES["step2_done"]:
        st.warning(
            "🔒 **Step 3 is locked until Step 2 finishes.** Complete **2️⃣ Step 2 · Build & Close Peptide** "
            "first so a verified linear/cyclic ncAA peptide structure is ready for docking."
        )

    def _on_step3_complete(info: dict[str, Any], meta: dict[str, Any]) -> None:
        if meta.get("mode") == "remote":
            rpay = info.get("result") or {}
            if rpay.get("dock_result"):
                dres_obj = rpay["dock_result"]
                pdb_list: list[tuple[str, str, str]] = []
                if rpay.get("best_complex_pdb_text"):
                    pdb_list.append((f"Best Docked Complex (ΔG = {dres_obj['best_dG_separated']:.2f} REU)", "best_complex.pdb", rpay["best_complex_pdb_text"]))
                m_map = rpay.get("model_pdbs") or {}
                for mr in dres_obj.get("models", []):
                    if mr["pdb"] in m_map and m_map[mr["pdb"]]:
                        pdb_list.append((
                            f"Rank #{mr['rank']} · {mr['pdb']} (ΔG={mr['dG_separated']:.2f}, ΔSASA={mr['dSASA_int']:.0f})",
                            mr["pdb"],
                            m_map[mr["pdb"]],
                        ))
                st.session_state["dock_result"] = dres_obj
                st.session_state["dock_pdb_choices"] = pdb_list
                st.session_state["dock_best_pdb_text"] = rpay.get("best_complex_pdb_text")
                st.session_state["dock_job_id"] = info["job_id"]
                st.session_state["dock_ncaa_meta"] = {
                    **meta["ncaa_meta"],
                    "peptide_chain": dres_obj.get("peptide_chain", meta["ncaa_meta"].get("peptide_chain", "P")),
                }
        else:
            dock_out = Path(meta["out_dir"])
            rjson = dock_out / "dock_result.json"
            if rjson.is_file():
                dres_obj = json.loads(rjson.read_text(encoding="utf-8"))
                pdb_list = []
                bp = Path(dres_obj["best_pdb"])
                best_txt = bp.read_text(encoding="utf-8", errors="replace") if bp.is_file() else ""
                if best_txt:
                    pdb_list.append((f"Best Docked Complex (ΔG = {dres_obj['best_dG_separated']:.2f} REU)", "best_complex.pdb", best_txt))
                for mr in dres_obj.get("models", []):
                    mp = dock_out / mr["pdb"]
                    if mp.is_file():
                        pdb_list.append((
                            f"Rank #{mr['rank']} · {mr['pdb']} (ΔG={mr['dG_separated']:.2f}, ΔSASA={mr['dSASA_int']:.0f})",
                            mr["pdb"],
                            mp.read_text(encoding="utf-8", errors="replace"),
                        ))
                st.session_state["dock_result"] = dres_obj
                st.session_state["dock_pdb_choices"] = pdb_list
                st.session_state["dock_best_pdb_text"] = best_txt
                st.session_state["dock_job_id"] = None
                st.session_state["dock_ncaa_meta"] = {
                    **meta["ncaa_meta"],
                    "peptide_chain": dres_obj.get("peptide_chain", meta["ncaa_meta"].get("peptide_chain", "P")),
                }

    step3_running = render_step_job_monitor("step3", _on_step3_complete, REMOTE_CLIENT)
    if step3_running:
        _render_active_job_lock_and_stop("step3", "Step 3 (Rigid-Body Docking)")

    col_rec, col_pep = st.columns(2)
    receptor_pdb_text: str | None = None
    use_demo_rec = False
    rec_chains_str = ""

    with col_rec:
        st.markdown("### Target Protein Receptor")
        rec_src = st.radio(
            "Receptor source",
            [
                "Built-in Fast Test Receptor (36-res 2-helix groove)",
                "Fetch from RCSB PDB (4-letter ID)",
                "Upload Receptor PDB (.pdb)",
            ],
            key="dock-rec-src",
        )
        if rec_src.startswith("Built-in"):
            use_demo_rec = True
            st.caption("Clean 36-residue antiparallel 2-helix binding-groove receptor (chain A, residues 1–36).")
        elif rec_src.startswith("Fetch"):
            c_id, c_btn = st.columns([1.4, 1])
            pdb_id = c_id.text_input("RCSB PDB ID", value="1YCR", max_chars=4, help="e.g., 1YCR (MDM2), 6I5I, 1BE9 (PDZ3)").strip().upper()
            rec_chains_str = st.text_input("Receptor chain(s) to keep (comma-separated, blank = all)", value="A", key="dock-rcsb-ch")
            if c_btn.button("⬇️ Fetch PDB", key="dock-fetch-rcsb"):
                try:
                    st.session_state["fetched_rec_pdb"] = fetch_rcsb_pdb(pdb_id)
                    st.session_state["fetched_rec_id"] = pdb_id
                    st.success(f"Fetched `{pdb_id}.pdb` from RCSB!")
                except Exception as exc:
                    st.error(f"Could not fetch {pdb_id}: {exc}")
            if st.session_state.get("fetched_rec_pdb"):
                receptor_pdb_text = st.session_state["fetched_rec_pdb"]
                st.caption(f"Loaded `{st.session_state.get('fetched_rec_id', 'RCSB')}.pdb` ({len(receptor_pdb_text.splitlines())} lines).")
        else:
            up_rec = st.file_uploader("Upload Receptor PDB", type=["pdb"], key="dock-up-rec")
            rec_chains_str = st.text_input("Receptor chain(s) to keep (blank = all protein chains)", value="", key="dock-up-ch")
            if up_rec is not None:
                receptor_pdb_text = up_rec.getvalue().decode("utf-8", errors="replace")

    ncaa_sources: dict[str, dict[str, Any]] = {}
    if is_remote_dock:
        for rj in REMOTE_JOBS:
            if rj.get("kind") == "pipeline" and rj.get("status") == "completed" and rj.get("has_params") and rj.get("has_resp_amber"):
                ncaa_sources[f"Step 1 QM/RESP Remote Job: {rj['tag']} ({rj['job_id']})"] = {
                    "tag": rj["tag"],
                    "params_source_job_id": rj["job_id"],
                }
    for tdir in TAGS:
        tag = tdir.name
        ncaa_sources[f"Published ncAA: {tag}"] = {
            "tag": tag,
            "published_tag": tag,
            "params": tdir / f"{tag}.params",
            "rotamers": tdir / f"{tag}_rotamers.pdb" if (tdir / f"{tag}_rotamers.pdb").exists() else None,
            "prepin": tdir / f"{tag}_amber.prepin" if (tdir / f"{tag}_amber.prepin").exists() else None,
            "frcmod": tdir / f"{tag}_amber.frcmod" if (tdir / f"{tag}_amber.frcmod").exists() else None,
        }
    if not is_remote_dock:
        for wdir in discover_workdirs():
            tag = wdir.name
            pp = wdir / "prototype" / f"{tag}.params"
            if pp.exists():
                ncaa_sources[f"Local Workdir: {tag} ({wdir})"] = {
                    "tag": tag,
                    "params": pp,
                    "rotamers": wdir / "prototype" / f"{tag}_rotamers.pdb" if (wdir / "prototype" / f"{tag}_rotamers.pdb").exists() else None,
                    "prepin": wdir / "resp" / f"{tag}_amber.prepin" if (wdir / "resp" / f"{tag}_amber.prepin").exists() else None,
                    "frcmod": wdir / "resp" / f"{tag}_amber.frcmod" if (wdir / "resp" / f"{tag}_amber.frcmod").exists() else None,
                }
    ncaa_sources["Canonical peptide only (no custom ncAA .params)"] = {"tag": None}

    with col_pep:
        st.markdown("### Peptide / Macrocycle Ligand")
        has_step2_pep = bool(st.session_state.get("bench_best_pdb_text"))
        s2_meta = st.session_state.get("bench_ncaa_meta") or {}
        pep_src_opts = []
        if has_step2_pep:
            pep_src_opts.append(f"Use Step 2 Relaxed Peptide ({s2_meta.get('tag', '?')}, {s2_meta.get('topology', 'linear')})")
        pep_src_opts += ["Build Peptide from Sequence", "Upload Peptide PDB (.pdb)"]
        pep_src = st.radio("Peptide source", pep_src_opts, key="dock-pep-src")

        # Auto-select the matching ncAA parameter set when using Step 2's peptide!
        ncaa_keys = list(ncaa_sources.keys())
        def_ncaa_idx = 0
        s2_tag = s2_meta.get("tag") if pep_src.startswith("Use Step 2") else None
        s2_src_jid = s2_meta.get("source_job_id") if pep_src.startswith("Use Step 2") else None
        if s2_src_jid:
            for idx, k in enumerate(ncaa_keys):
                if s2_src_jid in k:
                    def_ncaa_idx = idx
                    break
        elif s2_tag:
            for idx, k in enumerate(ncaa_keys):
                if ncaa_sources[k].get("tag") == s2_tag:
                    def_ncaa_idx = idx
                    break

        ncaa_choice = st.selectbox(
            "ncAA parameter set (loaded via -extra_res_fa)",
            ncaa_keys,
            index=def_ncaa_idx,
            key="dock-ncaa-sel",
        )
        ncaa_src = ncaa_sources[ncaa_choice]
        dock_tag = ncaa_src.get("tag")

        extra_dock_cands = [k for k in ncaa_keys if k != ncaa_choice and ncaa_sources[k].get("tag")]
        def_extra_dock = [k for k in extra_dock_cands if ncaa_sources[k].get("tag") in set(s2_meta.get("extra_tags") or [])]
        extra_dock_keys = st.multiselect(
            "Additional ncAA parameter sets (multi-ncAA peptides)",
            extra_dock_cands,
            default=def_extra_dock,
            key="dock-extra-ncaa",
        )

        if s2_tag and dock_tag != s2_tag:
            st.error(
                f"Tag mismatch! Step 2 peptide contains `{s2_tag}`, but you selected `{dock_tag or 'canonical'}`. "
                f"Select the `{s2_tag}` parameter set above to avoid missing-atom errors."
            )

        s2_topo_default = s2_meta.get("topology", "linear")
        dock_topo = st.radio(
            "Peptide Topology",
            ["linear", "cyclic"],
            index=0 if s2_topo_default == "linear" else 1,
            format_func=lambda m: "Linear Peptide" if m == "linear" else "Head-to-Tail Cyclic Macrocycle",
            horizontal=True,
            key="dock-topo",
        )
        dock_pep_chain = st.text_input("Peptide Chain ID", value="P", max_chars=1, key="dock-pep-ch").strip().upper() or "P"

        dock_pep_pdb_text: str | None = None
        dock_pep_seq: str | None = None
        dock_pep_job_id: str | None = None
        if pep_src.startswith("Use Step 2"):
            dock_pep_pdb_text = st.session_state.get("bench_best_pdb_text")
            dock_pep_job_id = st.session_state.get("bench_job_id")
            st.caption(f"Using Step 2 best relaxed peptide (`{s2_tag}`, {s2_topo_default}).")
        elif pep_src.startswith("Build Peptide"):
            def_dseq = f"ALA-GLY-{dock_tag}-GLY-ALA" if dock_tag else "ALA-GLY-PHE-GLY-ALA"
            dock_pep_seq = st.text_input("Peptide Sequence", value=def_dseq, key="dock-pep-seq")
        else:
            up_pep = st.file_uploader("Upload Peptide PDB", type=["pdb"], key="dock-up-pep")
            if up_pep is not None:
                dock_pep_pdb_text = up_pep.getvalue().decode("utf-8", errors="replace")

    st.divider()
    st.markdown("### Rigid-Body Docking Configuration (PyRosetta Workshop #7)")
    dock_mode_label = st.radio(
        "Docking Search Mode",
        [
            "Site-Defined Local Docking (known binding pocket)",
            "Global Surface Docking (blind Fibonacci sphere search)",
        ],
        horizontal=True,
        key="dock-mode-rad",
    )
    dock_mode = "site" if dock_mode_label.startswith("Site-Defined") else "global"

    d1, d2, d3 = st.columns(3)
    site_residues = ""
    site_xyz = ""
    site_radius = 8.0
    pocket_offset = 6.5
    surface_offset = 7.5
    n_global = 12
    top_k_keep = 5
    n_decoys = 5
    rot_sigma = 180.0
    trans_sigma = 2.5
    with d1:
        if dock_mode == "site":
            site_residues = st.text_input(
                "Binding-Site Receptor Residue(s) (PDB numbering)",
                value="8,12,26" if use_demo_rec else "",
                placeholder="e.g. 191,241,244 or A:191,A:241,A:244",
                key="dock-site-res",
            )
            site_xyz = st.text_input("Or explicit pocket XYZ (optional)", value="", placeholder="x,y,z", key="dock-site-xyz")
            site_radius = st.slider(
                "Rosetta SiteConstraint Distance Cutoff (Å)",
                4.0,
                16.0,
                8.0,
                step=0.5,
                help=(
                    "Standard Rosetta `SiteConstraint CA <res><chain> P FLAT_HARMONIC 0.0 1.0 <cutoff>` "
                    "loaded via `ConstraintSetMover` during `DockingProtocol` (zero penalty within cutoff)."
                ),
                key="dock-srad",
            )
        else:
            n_global = st.slider("Global Surface Orientations (Fibonacci sphere)", 4, 48, 12, key="dock-nglob")
            surface_offset = st.slider("Initial Surface Offset beyond R_rec (Å)", 4.0, 18.0, 7.5, step=0.5, key="dock-soff")
            top_k_keep = st.slider("Top-K Docked Models Saved for Step 4", 1, 10, 5, key="dock-topk")
    with d2:
        if dock_mode == "site":
            n_decoys = st.slider("DockingProtocol Decoys (n_decoys)", 1, 20, 5, key="dock-ndec")
            rot_sigma = st.slider(
                "RigidBodyPerturb Rotation σ (°)",
                0.0,
                180.0,
                180.0,
                step=15.0,
                help="180° samples full random 3D orientations around the `StartFrom` pocket center; lower values keep input orientation.",
                key="dock-rot",
            )
            trans_sigma = st.slider(
                "RigidBodyPerturb Translation σ (Å)",
                0.0,
                6.0,
                2.5,
                step=0.5,
                help="Gaussian translation jitter around `StartFrom` pocket center before `DockingProtocol`.",
                key="dock-trans",
            )
        else:
            st.caption("Each Fibonacci sphere orientation places the peptide outside the receptor, slides into VdW contact via `FaDockingSlideIntoContact`, and runs Rosetta's `DockingProtocol` (`local_refine`, `dock_min`, `sc_min`, `rt_min`).")
    with d3:
        use_dockmcm = st.checkbox(
            "Run full Rosetta DockingProtocol (dock_min + sc_min + rt_min)",
            value=True,
            help="Uncheck to run fast `DockMinMover` rigid-body minimization only (then refine in Step 4 FlexPepDock).",
            key="dock-mcm-on",
        )
        if dock_mode == "site":
            st.caption("Uses 100% native PyRosetta movers: `StartFrom` → `RigidBodyPerturbMover` → `ConstraintSetMover` (`SiteConstraint`) → `DockingProtocol`.")
        dock_seed = st.number_input("Random seed", value=42, step=1, key="dock-seed")

    tag_mismatch = bool(s2_tag and dock_tag != s2_tag)
    ready_rec = bool(use_demo_rec or receptor_pdb_text)
    ready_pep = bool(dock_pep_pdb_text or dock_pep_seq or dock_pep_job_id)

    if not RUNTIME["can_pyrosetta"]:
        st.warning(
            "PyRosetta is required for Step 3 Rigid-Body Docking. Connect your Mac/Ubuntu compute worker in "
            "the sidebar (**🌐 Remote Compute Backend**) or run `streamlit run app.py` locally."
        )
    elif is_remote_dock:
        if st.button(
            f"🎯 Run {dock_mode_label} on Remote Worker",
            type="primary",
            disabled=not (GATES["step2_done"] and not step3_running and ready_rec and ready_pep and not tag_mismatch),
            key="btn-dock-remote",
        ):
            payload: dict[str, Any] = {
                "dock_mode": dock_mode,
                "peptide_topology": dock_topo,
                "peptide_chain": dock_pep_chain,
                "n_global": int(n_global),
                "n_decoys": int(n_decoys),
                "top_k_refine": int(top_k_keep),
                "rot_sigma": float(rot_sigma),
                "trans_sigma": float(trans_sigma),
                "site_radius": float(site_radius),
                "pocket_offset": float(pocket_offset),
                "surface_offset": float(surface_offset),
                "skip_dockmcm": not use_dockmcm,
                "run_flexpepdock": False,
                "seed": int(dock_seed),
                "site_residues": site_residues,
                "site_xyz": site_xyz,
                "receptor_chains": rec_chains_str,
                "tag": dock_tag,
            }
            if use_demo_rec:
                payload["demo_receptor"] = True
            else:
                payload["receptor_pdb_text"] = receptor_pdb_text
            if dock_pep_job_id:
                payload["peptide_source_job_id"] = dock_pep_job_id
            elif dock_pep_pdb_text:
                payload["peptide_pdb_text"] = dock_pep_pdb_text
            else:
                payload["peptide_sequence"] = dock_pep_seq

            if ncaa_src.get("params_source_job_id"):
                payload["params_source_job_id"] = ncaa_src["params_source_job_id"]
            elif ncaa_src.get("published_tag") and ncaa_src["published_tag"] in (RUNTIME.get("published_tags") or []):
                payload["published_tag"] = ncaa_src["published_tag"]
            elif ncaa_src.get("params") and Path(ncaa_src["params"]).is_file():
                payload["params_text"] = Path(ncaa_src["params"]).read_text(encoding="utf-8", errors="replace")
                if ncaa_src.get("rotamers") and Path(ncaa_src["rotamers"]).is_file():
                    payload["rotamers_text"] = Path(ncaa_src["rotamers"]).read_text(encoding="utf-8", errors="replace")
            extra_dock_payload = _build_extra_ncaa_payload(extra_dock_keys, ncaa_sources, RUNTIME, primary_tag=dock_tag)
            if extra_dock_payload:
                payload["extra_ncaa_sources"] = extra_dock_payload

            try:
                sub = REMOTE_CLIENT.submit_dock(payload)
                launch_step_job(
                    "step3",
                    "remote",
                    sub["job_id"],
                    f"Step 3 {dock_mode_label}",
                    meta={
                        "mode": "remote",
                        "ncaa_meta": {
                            "tag": dock_tag,
                            "topology": dock_topo,
                            "peptide_chain": dock_pep_chain,
                            "params_source_job_id": ncaa_src.get("params_source_job_id"),
                            "published_tag": ncaa_src.get("published_tag"),
                            "extra_tags": [e["tag"] for e in extra_dock_payload],
                        },
                    },
                )
            except Exception as exc:
                st.error(f"Remote docking submission failed: {exc}")
    else:
        if st.button(
            f"🎯 Run {dock_mode_label}",
            type="primary",
            disabled=not (GATES["step2_done"] and not step3_running and ready_rec and ready_pep and not tag_mismatch),
            key="btn-dock-local",
        ):
            dock_out = Path(tempfile.mkdtemp(prefix=f"rosetta_dock_{dock_tag or 'PEP'}_"))
            cmd = [
                RUNTIME["compute_python"],
                str(SCRIPTS_NCAA / "run_docking_flexpepdock.py"),
                "--dock-mode", dock_mode,
                "--peptide-topology", dock_topo,
                "--peptide-chain", dock_pep_chain,
                "--n-global", str(int(n_global)),
                "--n-decoys", str(int(n_decoys)),
                "--top-k-refine", str(int(top_k_keep)),
                "--rot-sigma", str(float(rot_sigma)),
                "--trans-sigma", str(float(trans_sigma)),
                "--site-radius", str(float(site_radius)),
                "--pocket-offset", str(float(pocket_offset)),
                "--surface-offset", str(float(surface_offset)),
                "--no-flexpepdock",
                "--seed", str(int(dock_seed)),
                "--out-dir", str(dock_out),
            ]
            if not use_dockmcm:
                cmd.append("--skip-dockmcm")
            if site_residues.strip():
                cmd += ["--site-residues", site_residues.strip()]
            if site_xyz.strip():
                cmd += ["--site-xyz", site_xyz.strip()]
            if rec_chains_str.strip():
                cmd += ["--receptor-chains", rec_chains_str.strip()]
            if use_demo_rec:
                cmd.append("--demo-receptor")
            elif receptor_pdb_text:
                rp = dock_out / "input_receptor.pdb"
                rp.write_text(receptor_pdb_text, encoding="utf-8")
                cmd += ["--receptor-pdb", str(rp)]
            if dock_pep_pdb_text:
                pp = dock_out / "input_peptide.pdb"
                pp.write_text(dock_pep_pdb_text, encoding="utf-8")
                cmd += ["--peptide-pdb", str(pp)]
            elif dock_pep_seq:
                cmd += ["--peptide-sequence", dock_pep_seq]
            if ncaa_src.get("params") and Path(ncaa_src["params"]).is_file():
                cmd += ["--params", str(ncaa_src["params"])]
                if ncaa_src.get("rotamers") and Path(ncaa_src["rotamers"]).is_file():
                    cmd += ["--rotamers", str(ncaa_src["rotamers"])]
            if dock_tag:
                cmd += ["--tag", dock_tag]
            _append_extra_ncaa_local_flags(cmd, extra_dock_keys, ncaa_sources, kind="rosetta_dock", primary_tag=dock_tag)

            meta = {
                "mode": "local",
                "out_dir": str(dock_out),
                "ncaa_meta": {
                    "tag": dock_tag,
                    "topology": dock_topo,
                    "peptide_chain": dock_pep_chain,
                    "params_path": str(ncaa_src["params"]) if ncaa_src.get("params") else None,
                    "rotamers_path": str(ncaa_src["rotamers"]) if ncaa_src.get("rotamers") else None,
                    "prepin_path": str(ncaa_src["prepin"]) if ncaa_src.get("prepin") else None,
                    "frcmod_path": str(ncaa_src["frcmod"]) if ncaa_src.get("frcmod") else None,
                    "published_tag": ncaa_src.get("published_tag"),
                    "extra_tags": [ncaa_sources[k]["tag"] for k in extra_dock_keys if ncaa_sources[k].get("tag")],
                },
            }
            ljid = LOCAL_JOBS.start("step3", f"Step 3 {dock_mode_label}", [(f"dock_{dock_mode}", cmd)], ROOT, meta=meta)
            launch_step_job("step3", "local", ljid, f"Step 3 {dock_mode_label}", meta=meta)

    dres_cur = st.session_state.get("dock_result")
    dpdb_cur = st.session_state.get("dock_pdb_choices") or []
    if dres_cur:
        render_dock_dashboard(dres_cur, dpdb_cur, key_prefix="dock")
        c_n3a, c_n3b = st.columns([2.6, 1.0])
        c_n3a.success("✅ Docked candidate poses cached — ready for **Step 4 · FlexPepDock Refinement**.")
        c_n3b.button(
            "Next: Step 4 →",
            type="primary",
            use_container_width=True,
            key="btn-next-step4",
            on_click=_go_to_page,
            args=("4️⃣ Step 4 · FlexPepDock Refinement",),
        )


# --------------------------------------------------------------------------- #
# Step 4: Dedicated Rosetta FlexPepDock Refinement
# --------------------------------------------------------------------------- #
elif page == "4️⃣ Step 4 · FlexPepDock Refinement":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Step 4 of 5 · Official Rosetta FlexPepDockingProtocol (FlexPepDockingFlags)</div>
          <h1>4️⃣ FlexPepDock High-Resolution Refinement</h1>
          <p>Dedicated high-resolution flexible refinement of a docked protein–peptide complex using
          Rosetta’s <code>FlexPepDockingProtocol</code> (<code>-pep_refine</code>,
          <code>-min_receptor_bb</code>, <code>-ex1</code>/<code>-ex2aro</code>, rigid-body MCM jitter,
          and cyclic macrocycle ring-closure preservation). Tracks exact before-vs-after ΔG improvement
          and hands off directly to <b>Step 5 (Complex OpenMM MD)</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_runtime_strip(RUNTIME)
    is_remote_fpd = (REMOTE_CLIENT is not None and RUNTIME.get("mode") == "remote")

    if not GATES["step3_done"]:
        st.warning(
            "🔒 **Step 4 is locked until Step 3 finishes.** Complete **3️⃣ Step 3 · Rigid-Body Docking** "
            "first to generate a docked protein–peptide complex for FlexPepDock refinement."
        )

    def _on_step4_complete(info: dict[str, Any], meta: dict[str, Any]) -> None:
        if meta.get("mode") == "remote":
            rpay = info.get("result") or {}
            if rpay.get("fpd_result"):
                fres_obj = rpay["fpd_result"]
                pdb_list: list[tuple[str, str, str]] = []
                if rpay.get("best_refined_pdb_text"):
                    pdb_list.append((f"Best FlexPepDock (ΔG = {fres_obj['best_dG_separated']:.2f} REU)", "best_refined_complex.pdb", rpay["best_refined_pdb_text"]))
                m_map = rpay.get("model_pdbs") or {}
                for mr in fres_obj.get("models", []):
                    if mr["pdb"] in m_map and m_map[mr["pdb"]]:
                        pdb_list.append((
                            f"Rank #{mr['rank']} · {mr['pdb']} (ΔG={mr['dG_separated']:.2f}, ΔSASA={mr['dSASA_int']:.0f})",
                            mr["pdb"],
                            m_map[mr["pdb"]],
                        ))
                st.session_state["fpd_result"] = fres_obj
                st.session_state["fpd_pdb_choices"] = pdb_list
                st.session_state["fpd_best_pdb_text"] = rpay.get("best_refined_pdb_text")
                st.session_state["fpd_job_id"] = info["job_id"]
                st.session_state["fpd_ncaa_meta"] = {
                    **meta["ncaa_meta"],
                    "peptide_chain": fres_obj.get("peptide_chain", meta["ncaa_meta"].get("peptide_chain", "P")),
                }
        else:
            fpd_out = Path(meta["out_dir"])
            rjson = fpd_out / "fpd_result.json"
            if rjson.is_file():
                fres_obj = json.loads(rjson.read_text(encoding="utf-8"))
                pdb_list = []
                bp = Path(fres_obj["best_pdb"])
                best_txt = bp.read_text(encoding="utf-8", errors="replace") if bp.is_file() else ""
                if best_txt:
                    pdb_list.append((f"Best FlexPepDock (ΔG = {fres_obj['best_dG_separated']:.2f} REU)", "best_refined_complex.pdb", best_txt))
                for mr in fres_obj.get("models", []):
                    mp = fpd_out / mr["pdb"]
                    if mp.is_file():
                        pdb_list.append((
                            f"Rank #{mr['rank']} · {mr['pdb']} (ΔG={mr['dG_separated']:.2f}, ΔSASA={mr['dSASA_int']:.0f})",
                            mr["pdb"],
                            mp.read_text(encoding="utf-8", errors="replace"),
                        ))
                st.session_state["fpd_result"] = fres_obj
                st.session_state["fpd_pdb_choices"] = pdb_list
                st.session_state["fpd_best_pdb_text"] = best_txt
                st.session_state["fpd_job_id"] = None
                st.session_state["fpd_ncaa_meta"] = {
                    **meta["ncaa_meta"],
                    "peptide_chain": fres_obj.get("peptide_chain", meta["ncaa_meta"].get("peptide_chain", "P")),
                }

    step4_running = render_step_job_monitor("step4", _on_step4_complete, REMOTE_CLIENT)
    if step4_running:
        _render_active_job_lock_and_stop("step4", "Step 4 (FlexPepDock Refinement)")

    d_meta = st.session_state.get("dock_ncaa_meta") or {}
    step3_pdbs = st.session_state.get("dock_pdb_choices") or []

    c_in, c_cfg = st.columns([1.05, 1.15])
    with c_in:
        st.markdown("### Input Docked Complex & ncAA Parameters")
        src_opts: list[str] = []
        for lbl, fn, _txt in step3_pdbs:
            src_opts.append(f"Step 3: {lbl}")
        if is_remote_fpd:
            try:
                for dj in REMOTE_CLIENT.list_jobs():
                    if dj.get("kind") == "dock" and dj.get("status") == "completed":
                        lbl = f"Remote Dock Job: {dj['tag']} ({dj['job_id']})"
                        if lbl not in src_opts:
                            src_opts.append(lbl)
            except Exception:
                pass
        src_opts.append("Upload Pre-Positioned Complex PDB (.pdb)")
        fpd_cplx_choice = st.selectbox("Starting Complex Pose", src_opts, key="fpd-cplx-sel")

        fpd_cplx_text: str | None = None
        fpd_dock_job_id: str | None = None
        fpd_dock_model_fn = "best_complex.pdb"
        if fpd_cplx_choice.startswith("Step 3:"):
            orig_lbl = fpd_cplx_choice[len("Step 3: "):]
            _, fpd_dock_model_fn, fpd_cplx_text = next(c for c in step3_pdbs if c[0] == orig_lbl)
            fpd_dock_job_id = st.session_state.get("dock_job_id")
            st.caption(f"Selected `{fpd_dock_model_fn}` from Step 3.")
        elif fpd_cplx_choice.startswith("Remote Dock Job:"):
            fpd_dock_job_id = fpd_cplx_choice.split("(")[-1].rstrip(")")
            st.caption(f"Will load `best_complex.pdb` from remote job `{fpd_dock_job_id}`.")
        else:
            up_fc = st.file_uploader("Upload Complex PDB (receptor first, peptide last)", type=["pdb"], key="fpd-up-cplx")
            if up_fc is not None:
                fpd_cplx_text = up_fc.getvalue().decode("utf-8", errors="replace")

        # Build ncAA param sources and auto-select matching tag from Step 3
        fpd_ncaa_sources: dict[str, dict[str, Any]] = {}
        if is_remote_fpd:
            for pj in REMOTE_JOBS:
                if pj.get("kind") == "pipeline" and pj.get("status") == "completed" and pj.get("has_params") and pj.get("has_resp_amber"):
                    fpd_ncaa_sources[f"Step 1 QM/RESP Remote Job: {pj['tag']} ({pj['job_id']})"] = {
                        "tag": pj["tag"],
                        "params_source_job_id": pj["job_id"],
                    }
        for tdir in TAGS:
            t = tdir.name
            fpd_ncaa_sources[f"Published ncAA: {t}"] = {
                "tag": t,
                "published_tag": t,
                "params": tdir / f"{t}.params",
                "rotamers": tdir / f"{t}_rotamers.pdb" if (tdir / f"{t}_rotamers.pdb").exists() else None,
                "prepin": tdir / f"{t}_amber.prepin" if (tdir / f"{t}_amber.prepin").exists() else None,
                "frcmod": tdir / f"{t}_amber.frcmod" if (tdir / f"{t}_amber.frcmod").exists() else None,
            }
        if not is_remote_fpd:
            for wdir in discover_workdirs():
                t = wdir.name
                pp = wdir / "prototype" / f"{t}.params"
                if pp.exists():
                    fpd_ncaa_sources[f"Local Workdir: {t} ({wdir})"] = {
                        "tag": t,
                        "params": pp,
                        "rotamers": wdir / "prototype" / f"{t}_rotamers.pdb" if (wdir / "prototype" / f"{t}_rotamers.pdb").exists() else None,
                        "prepin": wdir / "resp" / f"{t}_amber.prepin" if (wdir / "resp" / f"{t}_amber.prepin").exists() else None,
                        "frcmod": wdir / "resp" / f"{t}_amber.frcmod" if (wdir / "resp" / f"{t}_amber.frcmod").exists() else None,
                    }
        fpd_ncaa_sources["Canonical peptide only (no custom ncAA .params)"] = {"tag": None}

        fpd_keys = list(fpd_ncaa_sources.keys())
        def_fpd_idx = 0
        if d_meta.get("params_source_job_id"):
            for i, k in enumerate(fpd_keys):
                if d_meta["params_source_job_id"] in k:
                    def_fpd_idx = i
                    break
        elif d_meta.get("tag"):
            for i, k in enumerate(fpd_keys):
                if fpd_ncaa_sources[k].get("tag") == d_meta["tag"]:
                    def_fpd_idx = i
                    break
        fpd_ncaa_choice = st.selectbox("ncAA parameter set (-extra_res_fa)", fpd_keys, index=def_fpd_idx, key="fpd-ncaa-sel")
        fpd_ncaa_src = fpd_ncaa_sources[fpd_ncaa_choice]
        fpd_tag = fpd_ncaa_src.get("tag")

        extra_fpd_cands = [k for k in fpd_keys if k != fpd_ncaa_choice and fpd_ncaa_sources[k].get("tag")]
        def_extra_fpd = [k for k in extra_fpd_cands if fpd_ncaa_sources[k].get("tag") in set(d_meta.get("extra_tags") or [])]
        extra_fpd_keys = st.multiselect(
            "Additional ncAA parameter sets (multi-ncAA peptides)",
            extra_fpd_cands,
            default=def_extra_fpd,
            key="fpd-extra-ncaa",
        )

        fpd_pep_chain = st.text_input("Peptide Chain ID", value=d_meta.get("peptide_chain", "P"), max_chars=1, key="fpd-pep-ch").strip().upper() or "P"
        fpd_topo = st.radio(
            "Peptide Topology",
            ["linear", "cyclic"],
            index=0 if d_meta.get("topology", "linear") == "linear" else 1,
            horizontal=True,
            key="fpd-topo",
        )

    with c_cfg:
        st.markdown("### FlexPepDock Protocol Settings (`FlexPepDockingFlags`)")
        fc1, fc2 = st.columns(2)
        with fc1:
            fpd_nstruct = st.slider("Refinement Decoys (`n_struct`)", 1, 20, 4, key="fpd-nstruct")
            fpd_rb_rot = st.slider("Initial Rigid-Body Rotation Jitter (`rb_rot_size`, °)", 0.0, 45.0, 5.0, step=1.0, key="fpd-rot")
            fpd_rb_trans = st.slider("Initial Rigid-Body Translation Jitter (`rb_trans_size`, Å)", 0.0, 6.0, 1.0, step=0.25, key="fpd-trans")
            fpd_seed = st.number_input("Random seed (`-jran`)", value=42, step=1, key="fpd-seed")
        with fc2:
            fpd_min_rec_bb = st.checkbox(
                "`-min_receptor_bb` (flexible receptor interface backbone)",
                value=False,
                help="Default OFF keeps receptor backbone rigid while interface sidechains & peptide flex. Turn ON for induced-fit pockets (slower).",
                key="fpd-minbb",
            )
            fpd_lowres = st.checkbox(
                "`-lowres_preoptimize` (centroid pre-optimization)",
                value=False,
                disabled=(fpd_tag is not None),
                help="Centroid pre-optimization is only valid for canonical peptides (custom full-atom ncAA .params lack centroid types).",
                key="fpd-lowres",
            )
            fpd_ex1 = st.checkbox("`-ex1` (extra χ1 rotamers)", value=True, key="fpd-ex1")
            fpd_ex2aro = st.checkbox("`-ex2aro` (extra aromatic χ2 rotamers)", value=True, key="fpd-ex2")
            fpd_use_isc = st.checkbox("`-use_input_sc` (preserve input rotamers)", value=True, key="fpd-isc")

        fpd_cyc_w = 5.0
        fpd_iface_r = 8.0
        if fpd_topo == "cyclic":
            st.caption("**Cyclic Macrocycle Closure Guard:** After FlexPepDock MCM, re-applies `DeclareBond` + `PeptideCyclizeMover` + constrained interface relaxation so the ring bond stays at `1.33 Å`.")
            g1, g2 = st.columns(2)
            fpd_cyc_w = g1.slider("Cyclic Closure Constraint Weight", 1.0, 15.0, 5.0, step=1.0, key="fpd-cycw")
            fpd_iface_r = g2.slider("Interface Sidechain Relax Radius (Å)", 4.0, 12.0, 8.0, step=1.0, key="fpd-rad")

    ready_fpd = bool(fpd_dock_job_id or fpd_cplx_text)
    if not RUNTIME["can_pyrosetta"]:
        st.warning(
            "PyRosetta is required for Step 4 FlexPepDock Refinement. Connect your Mac/Ubuntu compute worker in "
            "the sidebar (**🌐 Remote Compute Backend**) or run `streamlit run app.py` locally."
        )
    elif is_remote_fpd:
        if st.button(
            f"✨ Run FlexPepDock Refinement ({fpd_nstruct} decoys) on Remote Worker",
            type="primary",
            disabled=not (GATES["step3_done"] and not step4_running and ready_fpd),
            key="btn-fpd-remote",
        ):
            payload: dict[str, Any] = {
                "tag": fpd_tag,
                "peptide_chain": fpd_pep_chain,
                "peptide_topology": fpd_topo,
                "n_struct": int(fpd_nstruct),
                "lowres_preoptimize": bool(fpd_lowres),
                "min_receptor_bb": bool(fpd_min_rec_bb),
                "ex1": bool(fpd_ex1),
                "ex2aro": bool(fpd_ex2aro),
                "use_input_sc": bool(fpd_use_isc),
                "rb_rot_size": float(fpd_rb_rot),
                "rb_trans_size": float(fpd_rb_trans),
                "cyclic_closure_weight": float(fpd_cyc_w),
                "interface_relax_radius": float(fpd_iface_r),
                "seed": int(fpd_seed),
            }
            if fpd_dock_job_id:
                payload["dock_job_id"] = fpd_dock_job_id
                payload["dock_model_pdb"] = fpd_dock_model_fn
            else:
                payload["complex_pdb_text"] = fpd_cplx_text

            if fpd_ncaa_src.get("params_source_job_id"):
                payload["params_source_job_id"] = fpd_ncaa_src["params_source_job_id"]
            elif fpd_ncaa_src.get("published_tag") and fpd_ncaa_src["published_tag"] in (RUNTIME.get("published_tags") or []):
                payload["published_tag"] = fpd_ncaa_src["published_tag"]
            elif fpd_ncaa_src.get("params") and Path(fpd_ncaa_src["params"]).is_file():
                payload["params_text"] = Path(fpd_ncaa_src["params"]).read_text(encoding="utf-8", errors="replace")
                if fpd_ncaa_src.get("rotamers") and Path(fpd_ncaa_src["rotamers"]).is_file():
                    payload["rotamers_text"] = Path(fpd_ncaa_src["rotamers"]).read_text(encoding="utf-8", errors="replace")
            extra_fpd_payload = _build_extra_ncaa_payload(extra_fpd_keys, fpd_ncaa_sources, RUNTIME, primary_tag=fpd_tag)
            if extra_fpd_payload:
                payload["extra_ncaa_sources"] = extra_fpd_payload

            try:
                sub = REMOTE_CLIENT.submit_flexpepdock(payload)
                launch_step_job(
                    "step4",
                    "remote",
                    sub["job_id"],
                    f"Step 4 FlexPepDock ({fpd_nstruct} decoys)",
                    meta={
                        "mode": "remote",
                        "ncaa_meta": {
                            "tag": fpd_tag,
                            "topology": fpd_topo,
                            "peptide_chain": fpd_pep_chain,
                            "params_source_job_id": fpd_ncaa_src.get("params_source_job_id"),
                            "published_tag": fpd_ncaa_src.get("published_tag"),
                            "extra_tags": [e["tag"] for e in extra_fpd_payload],
                        },
                    },
                )
            except Exception as exc:
                st.error(f"Remote FlexPepDock submission failed: {exc}")
    else:
        if st.button(
            f"✨ Run FlexPepDock Refinement ({fpd_nstruct} decoys)",
            type="primary",
            disabled=not (GATES["step3_done"] and not step4_running and ready_fpd),
            key="btn-fpd-local",
        ):
            fpd_out = Path(tempfile.mkdtemp(prefix=f"rosetta_fpd_{fpd_tag or 'PEP'}_"))
            cp = fpd_out / "input_complex.pdb"
            cp.write_text(fpd_cplx_text or "", encoding="utf-8")
            cmd = [
                RUNTIME["compute_python"],
                str(SCRIPTS_NCAA / "run_flexpepdock.py"),
                "--complex-pdb", str(cp),
                "--peptide-chain", fpd_pep_chain,
                "--peptide-topology", fpd_topo,
                "--n-struct", str(int(fpd_nstruct)),
                "--rb-rot-size", str(float(fpd_rb_rot)),
                "--rb-trans-size", str(float(fpd_rb_trans)),
                "--cyclic-closure-weight", str(float(fpd_cyc_w)),
                "--interface-relax-radius", str(float(fpd_iface_r)),
                "--seed", str(int(fpd_seed)),
                "--out-dir", str(fpd_out),
            ]
            if fpd_lowres:
                cmd.append("--lowres-preoptimize")
            if fpd_min_rec_bb:
                cmd.append("--min-receptor-bb")
            if not fpd_ex1:
                cmd.append("--no-ex1")
            if not fpd_ex2aro:
                cmd.append("--no-ex2aro")
            if not fpd_use_isc:
                cmd.append("--no-use-input-sc")
            if fpd_ncaa_src.get("params") and Path(fpd_ncaa_src["params"]).is_file():
                cmd += ["--params", str(fpd_ncaa_src["params"])]
                if fpd_ncaa_src.get("rotamers") and Path(fpd_ncaa_src["rotamers"]).is_file():
                    cmd += ["--rotamers", str(fpd_ncaa_src["rotamers"])]
            if fpd_tag:
                cmd += ["--tag", fpd_tag]
            _append_extra_ncaa_local_flags(cmd, extra_fpd_keys, fpd_ncaa_sources, kind="rosetta_dock", primary_tag=fpd_tag)

            meta = {
                "mode": "local",
                "out_dir": str(fpd_out),
                "ncaa_meta": {
                    "tag": fpd_tag,
                    "topology": fpd_topo,
                    "peptide_chain": fpd_pep_chain,
                    "prepin_path": str(fpd_ncaa_src["prepin"]) if fpd_ncaa_src.get("prepin") else None,
                    "frcmod_path": str(fpd_ncaa_src["frcmod"]) if fpd_ncaa_src.get("frcmod") else None,
                    "published_tag": fpd_ncaa_src.get("published_tag"),
                    "extra_tags": [fpd_ncaa_sources[k]["tag"] for k in extra_fpd_keys if fpd_ncaa_sources[k].get("tag")],
                },
            }
            ljid = LOCAL_JOBS.start("step4", f"Step 4 FlexPepDock ({fpd_nstruct} decoys)", [("flexpepdock_refine", cmd)], ROOT, meta=meta)
            launch_step_job("step4", "local", ljid, f"Step 4 FlexPepDock ({fpd_nstruct} decoys)", meta=meta)

    fres_cur = st.session_state.get("fpd_result")
    fpdb_cur = st.session_state.get("fpd_pdb_choices") or []
    if fres_cur:
        render_fpd_dashboard(fres_cur, fpdb_cur, key_prefix="fpd")
        c_n4a, c_n4b = st.columns([2.6, 1.0])
        c_n4a.success("✅ FlexPepDock-refined complex cached — ready for **Step 5 · Explicit TIP3P OpenMM MD**.")
        c_n4b.button(
            "Next: Step 5 →",
            type="primary",
            use_container_width=True,
            key="btn-next-step5",
            on_click=_go_to_page,
            args=("5️⃣ Step 5 · Complex OpenMM MD",),
        )


# --------------------------------------------------------------------------- #
# Step 5: Canonical AmberTools (TIP3P) + OpenMM Complex MD
# --------------------------------------------------------------------------- #
elif page == "5️⃣ Step 5 · Complex OpenMM MD":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Step 5 of 5 · Pure AmberTools (tleap TIP3PBOX + Na⁺/Cl⁻) → OpenMM PME/NPT MD (Zero Rosetta)</div>
          <h1>5️⃣ Canonical AmberTools + OpenMM Explicit-Solvent Complex MD</h1>
          <p>Seamlessly converts the Rosetta complex into a pure AMBER <code>ff14SB + GAFF2 + TIP3P</code>
          explicit-solvent simulation (matching the <code>Ambertools-OpenMM-MD</code> workflow): strips all Rosetta
          hydrogens so <code>tleap</code> builds exact AMBER templates, solvates in a <code>TIP3PBOX</code> water box
          with Na⁺/Cl⁻ neutralization &amp; physiological salt, runs GPU-accelerated OpenMM PME/NPT MD
          (<code>CUDA</code> → <code>OpenCL</code> → <code>CPU</code>), and exports ready-to-run
          <code>complex.prmtop</code> / <code>complex.inpcrd</code> / <code>run_openmm_explicit.py</code>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_runtime_strip(RUNTIME)
    is_remote_md = (REMOTE_CLIENT is not None and RUNTIME.get("mode") == "remote")

    if not GATES["step4_done"]:
        st.warning(
            "🔒 **Step 5 is locked until Step 4 finishes.** Complete **4️⃣ Step 4 · FlexPepDock Refinement** "
            "first so the refined protein–peptide complex is ready for explicit-solvent TIP3P MD."
        )

    def _on_step5_complete(info: dict[str, Any], meta: dict[str, Any]) -> None:
        if meta.get("mode") == "remote":
            rpay = info.get("result") or {}
            mres_obj = rpay.get("complex_md_result")
            if mres_obj:
                pdb_list: list[tuple[str, str, str]] = []
                if rpay.get("final_pdb_text"):
                    pdb_list.append((f"Final MD Complex ({mres_obj.get('md_ps', 0)} ps)", "complex_md_final.pdb", rpay["final_pdb_text"]))
                if rpay.get("minimized_pdb_text"):
                    pdb_list.append(("Energy-Minimized Complex", "complex_md_minimized.pdb", rpay["minimized_pdb_text"]))
                if meta.get("pre_md_pdb_text"):
                    pdb_list.append(("Pre-MD Refined Complex (Step 4)", "pre_md_complex.pdb", meta["pre_md_pdb_text"]))
                st.session_state["complex_md_result"] = mres_obj
                st.session_state["complex_md_pdb_choices"] = pdb_list
                st.session_state["complex_md_tag"] = meta.get("tag")
                st.session_state["complex_md_script_text"] = rpay.get("standalone_script_text")
                st.session_state["complex_md_remote_job_id"] = info["job_id"]
                st.session_state["complex_md_local_dir"] = None
        else:
            md_out = Path(meta["out_dir"])
            rjson = md_out / "complex_md_result.json"
            if rjson.is_file():
                mres_obj = json.loads(rjson.read_text(encoding="utf-8"))
                pdb_list = []
                fp = Path(mres_obj.get("final_pdb", ""))
                mp = Path(mres_obj.get("minimized_pdb", ""))
                if fp.is_file():
                    pdb_list.append((f"Final MD Complex ({mres_obj.get('md_ps', 0)} ps)", "complex_md_final.pdb", fp.read_text(encoding="utf-8", errors="replace")))
                if mp.is_file():
                    pdb_list.append(("Energy-Minimized Complex", "complex_md_minimized.pdb", mp.read_text(encoding="utf-8", errors="replace")))
                if meta.get("pre_md_pdb_text"):
                    pdb_list.append(("Pre-MD Refined Complex (Step 4)", "pre_md_complex.pdb", meta["pre_md_pdb_text"]))
                scr_p = Path(mres_obj.get("standalone_script", ""))
                st.session_state["complex_md_result"] = mres_obj
                st.session_state["complex_md_pdb_choices"] = pdb_list
                st.session_state["complex_md_tag"] = meta.get("tag")
                st.session_state["complex_md_script_text"] = scr_p.read_text(encoding="utf-8", errors="replace") if scr_p.is_file() else None
                st.session_state["complex_md_remote_job_id"] = None
                st.session_state["complex_md_local_dir"] = str(md_out)

    step5_running = render_step_job_monitor("step5", _on_step5_complete, REMOTE_CLIENT)
    if step5_running:
        _render_active_job_lock_and_stop("step5", "Step 5 (Explicit TIP3P OpenMM MD)")

    f_meta = st.session_state.get("fpd_ncaa_meta") or {}
    d_meta = st.session_state.get("dock_ncaa_meta") or {}
    active_meta = f_meta if st.session_state.get("fpd_best_pdb_text") else d_meta
    has_step4_cplx = bool(st.session_state.get("fpd_best_pdb_text"))
    has_step3_cplx = bool(st.session_state.get("dock_best_pdb_text"))

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("### Refined Complex Input")
        cplx_opts = []
        if has_step4_cplx:
            cplx_opts.append(f"Use Step 4 Best FlexPepDock Complex ({f_meta.get('tag') or 'PEP'}, {f_meta.get('topology', 'linear')})")
        if has_step3_cplx:
            cplx_opts.append(f"Use Step 3 Best Docked Complex ({d_meta.get('tag') or 'PEP'}, {d_meta.get('topology', 'linear')})")
        if is_remote_md:
            try:
                for rj in REMOTE_CLIENT.list_jobs():
                    if rj.get("kind") in ("flexpepdock", "dock") and rj.get("status") == "completed":
                        prefix = "Remote FlexPepDock Job" if rj["kind"] == "flexpepdock" else "Remote Dock Job"
                        lbl = f"{prefix}: {rj['tag']} ({rj['job_id']})"
                        if lbl not in cplx_opts:
                            cplx_opts.append(lbl)
            except Exception:
                pass
        cplx_opts.append("Upload Docked Complex PDB (.pdb)")
        cplx_choice = st.selectbox("Complex source", cplx_opts, key="md-cplx-src")

        md_complex_pdb_text: str | None = None
        md_fpd_job_id: str | None = None
        md_dock_job_id: str | None = None
        if cplx_choice.startswith("Use Step 4"):
            md_complex_pdb_text = st.session_state.get("fpd_best_pdb_text")
            md_fpd_job_id = st.session_state.get("fpd_job_id")
            st.caption("Loaded Step 4 best FlexPepDock-refined complex from session.")
        elif cplx_choice.startswith("Use Step 3"):
            md_complex_pdb_text = st.session_state.get("dock_best_pdb_text")
            md_dock_job_id = st.session_state.get("dock_job_id")
            st.caption("Loaded Step 3 best rigid-docked complex from session.")
        elif cplx_choice.startswith("Remote FlexPepDock Job:"):
            md_fpd_job_id = cplx_choice.split("(")[-1].rstrip(")")
            st.caption(f"Will load `best_refined_complex.pdb` from remote job `{md_fpd_job_id}`.")
        elif cplx_choice.startswith("Remote Dock Job:"):
            md_dock_job_id = cplx_choice.split("(")[-1].rstrip(")")
            st.caption(f"Will load `best_complex.pdb` from remote job `{md_dock_job_id}`.")
        else:
            up_mc = st.file_uploader("Upload Docked Complex PDB", type=["pdb"], key="md-up-cplx")
            if up_mc is not None:
                md_complex_pdb_text = up_mc.getvalue().decode("utf-8", errors="replace")

        md_pep_chain = st.text_input("Peptide Chain ID", value=active_meta.get("peptide_chain", "P"), max_chars=1, key="md-pep-ch").strip().upper() or "P"
        md_topo = st.radio(
            "Peptide Topology",
            ["linear", "cyclic"],
            index=0 if active_meta.get("topology", "linear") == "linear" else 1,
            horizontal=True,
            key="md-topo",
        )

    with c_right:
        st.markdown("### ncAA AMBER Force-Field Parameters")
        amber_sources: dict[str, dict[str, Any]] = {}
        if is_remote_md:
            for pj in REMOTE_JOBS:
                if pj.get("kind") == "pipeline" and pj.get("status") == "completed" and pj.get("has_resp_amber"):
                    amber_sources[f"Step 1 QM/RESP Remote Job: {pj['tag']} ({pj['job_id']})"] = {
                        "tag": pj["tag"],
                        "params_source_job_id": pj["job_id"],
                    }
        for tdir in TAGS:
            t = tdir.name
            if (tdir / f"{t}_amber.prepin").exists() and (tdir / f"{t}_amber.frcmod").exists():
                amber_sources[f"Published ncAA: {t}"] = {
                    "tag": t,
                    "published_tag": t,
                    "prepin": tdir / f"{t}_amber.prepin",
                    "frcmod": tdir / f"{t}_amber.frcmod",
                    "gaff2": tdir / f"{t}_gaff2.frcmod" if (tdir / f"{t}_gaff2.frcmod").exists() else None,
                }
        if not is_remote_md:
            for wdir in discover_workdirs():
                t = wdir.name
                prp = wdir / "resp" / f"{t}_amber.prepin"
                frc = wdir / "resp" / f"{t}_amber.frcmod"
                if prp.exists() and frc.exists():
                    amber_sources[f"Local Workdir (QM/RESP): {t} ({wdir})"] = {
                        "tag": t,
                        "prepin": prp,
                        "frcmod": frc,
                        "gaff2": wdir / "resp" / f"{t}_gaff2.frcmod" if (wdir / "resp" / f"{t}_gaff2.frcmod").exists() else None,
                    }
        amber_sources["Canonical peptide only (standard ff14SB)"] = {"tag": None}
        amber_sources["Upload _amber.prepin + _amber.frcmod"] = {"upload": True}

        amb_keys = list(amber_sources.keys())
        def_amb_idx = 0
        if active_meta.get("params_source_job_id"):
            for i, k in enumerate(amb_keys):
                if active_meta["params_source_job_id"] in k:
                    def_amb_idx = i
                    break
        elif active_meta.get("tag"):
            for i, k in enumerate(amb_keys):
                if amber_sources[k].get("tag") == active_meta["tag"]:
                    def_amb_idx = i
                    break
        amb_choice = st.selectbox("AMBER ncAA parameter source", amb_keys, index=def_amb_idx, key="md-amb-sel")
        amb_src = amber_sources[amb_choice]

        extra_amb_cands = [k for k in amb_keys if k != amb_choice and amber_sources[k].get("tag")]
        def_extra_amb = [k for k in extra_amb_cands if amber_sources[k].get("tag") in set(active_meta.get("extra_tags") or [])]
        extra_amb_keys = st.multiselect(
            "Additional AMBER ncAA parameter sets (multi-ncAA peptides)",
            extra_amb_cands,
            default=def_extra_amb,
            key="md-extra-ncaa",
        )

        md_tag = amb_src.get("tag") or active_meta.get("tag")
        up_pre_txt = up_frc_txt = up_gaff_txt = None
        if amb_src.get("upload"):
            u_p = st.file_uploader("Upload _amber.prepin", type=["prepin", "prep", "txt"], key="md-up-pre")
            u_f = st.file_uploader("Upload _amber.frcmod", type=["frcmod", "txt"], key="md-up-frc")
            u_g = st.file_uploader("Optional _gaff2.frcmod", type=["frcmod", "txt"], key="md-up-gaff")
            if u_p:
                up_pre_txt = u_p.getvalue().decode("utf-8", errors="replace")
            if u_f:
                up_frc_txt = u_f.getvalue().decode("utf-8", errors="replace")
            if u_g:
                up_gaff_txt = u_g.getvalue().decode("utf-8", errors="replace")

        solvent_choice = st.radio(
            "Solvent & Electrostatics Model",
            [
                "Explicit Solvent · TIP3PBOX + Na⁺/Cl⁻ + PME/NPT (Recommended · Ambertools-OpenMM-MD)",
                "Implicit Solvent · GBn2 (fast CPU preview)",
            ],
            index=0,
            key="md-solv-model",
        )
        solvent_model = "explicit_tip3p" if solvent_choice.startswith("Explicit") else "implicit_gbn2"

        s_c1, s_c2, s_c3 = st.columns(3)
        if solvent_model == "explicit_tip3p":
            box_pad_a = s_c1.slider("TIP3PBOX Padding (Å)", 8.0, 15.0, 10.0, step=1.0, key="md-pad")
            ionic_m = s_c2.selectbox("Ionic Strength (NaCl)", [0.15, 0.0], format_func=lambda x: "0.15 M physiological NaCl" if x > 0 else "0.0 M (neutralize only)", key="md-ion")
        else:
            box_pad_a = 10.0
            ionic_m = 0.0
            s_c1.caption("Implicit GBn2 (`mbondi3`)")
            s_c2.caption("No periodic water box")
        plat_choice = s_c3.selectbox("OpenMM Platform", ["auto", "CUDA", "OpenCL", "CPU"], index=0, help="auto picks CUDA → OpenCL (Apple Silicon GPU) → CPU", key="md-plat")

        m_c1, m_c2, m_c3 = st.columns(3)
        cplx_md_ps = m_c1.slider("MD Duration (ps; 0 = minimize only)", 0, 200, 10, step=5, key="md-ps-sl")
        cplx_temp_k = m_c2.number_input("Temperature (K)", min_value=100.0, max_value=450.0, value=300.0, step=10.0, key="md-temp")
        cplx_rest_k = m_c3.slider(
            "Receptor Backbone Restraint (kcal/mol/Å²)",
            0.0, 5.0, 1.0, step=0.5,
            help="Light harmonic restraint on receptor N/CA/C during equilibration (0.0 = completely free unrestrained NPT production).",
            key="md-rest",
        )

    ready_md = bool(md_fpd_job_id or md_dock_job_id or md_complex_pdb_text)
    solv_btn_tag = "Explicit TIP3P PME/NPT" if solvent_model == "explicit_tip3p" else "Implicit GBn2"
    if not RUNTIME["can_amber_md"]:
        st.warning(
            "AmberTools `tleap` + OpenMM are required for Step 5 Complex MD. Connect your Mac/Ubuntu compute worker "
            "in the sidebar (**🌐 Remote Compute Backend**) or run `streamlit run app.py` locally."
        )
    elif is_remote_md:
        if st.button(
            f"🔥 Run AmberTools + OpenMM {solv_btn_tag} MD ({cplx_md_ps} ps) on Remote Worker",
            type="primary",
            disabled=not (GATES["step4_done"] and not step5_running and ready_md),
            key="btn-cplxmd-remote",
        ):
            payload: dict[str, Any] = {
                "tag": md_tag,
                "peptide_chain": md_pep_chain,
                "peptide_topology": md_topo,
                "solvent_model": solvent_model,
                "box_pad_a": float(box_pad_a),
                "ionic_strength_m": float(ionic_m),
                "platform": plat_choice,
                "md_ps": float(cplx_md_ps),
                "temperature_k": float(cplx_temp_k),
                "receptor_restraint_k": float(cplx_rest_k),
            }
            if md_fpd_job_id:
                payload["fpd_job_id"] = md_fpd_job_id
            elif md_dock_job_id:
                payload["dock_job_id"] = md_dock_job_id
            else:
                payload["complex_pdb_text"] = md_complex_pdb_text

            if amb_src.get("params_source_job_id"):
                payload["params_source_job_id"] = amb_src["params_source_job_id"]
            elif amb_src.get("published_tag") and amb_src["published_tag"] in (RUNTIME.get("published_tags") or []):
                payload["published_tag"] = amb_src["published_tag"]
            elif amb_src.get("prepin") and amb_src.get("frcmod"):
                payload["prepin_text"] = Path(amb_src["prepin"]).read_text(encoding="utf-8", errors="replace")
                payload["frcmod_text"] = Path(amb_src["frcmod"]).read_text(encoding="utf-8", errors="replace")
                if amb_src.get("gaff2") and Path(amb_src["gaff2"]).is_file():
                    payload["gaff2_frcmod_text"] = Path(amb_src["gaff2"]).read_text(encoding="utf-8", errors="replace")
            elif up_pre_txt and up_frc_txt:
                payload["prepin_text"] = up_pre_txt
                payload["frcmod_text"] = up_frc_txt
                if up_gaff_txt:
                    payload["gaff2_frcmod_text"] = up_gaff_txt
            extra_md_payload = _build_extra_ncaa_payload(extra_amb_keys, amber_sources, RUNTIME, primary_tag=md_tag)
            if extra_md_payload:
                payload["extra_ncaa_sources"] = extra_md_payload

            try:
                sub = REMOTE_CLIENT.submit_complex_md(payload)
                launch_step_job(
                    "step5",
                    "remote",
                    sub["job_id"],
                    f"Step 5 {solv_btn_tag} MD ({cplx_md_ps} ps)",
                    meta={"mode": "remote", "tag": md_tag, "pre_md_pdb_text": md_complex_pdb_text},
                )
            except Exception as exc:
                st.error(f"Remote Complex MD submission failed: {exc}")
    else:
        if st.button(
            f"🔥 Run AmberTools + OpenMM {solv_btn_tag} MD ({cplx_md_ps} ps)",
            type="primary",
            disabled=not (GATES["step4_done"] and not step5_running and ready_md),
            key="btn-cplxmd-local",
        ):
            md_out = Path(tempfile.mkdtemp(prefix=f"rosetta_cplxmd_{md_tag or 'PEP'}_"))
            cp = md_out / "input_complex.pdb"
            cp.write_text(md_complex_pdb_text or "", encoding="utf-8")
            cmd = [
                RUNTIME["compute_python"],
                str(SCRIPTS_NCAA / "run_complex_md.py"),
                "--complex-pdb", str(cp),
                "--peptide-chain", md_pep_chain,
                "--peptide-topology", md_topo,
                "--solvent-model", solvent_model,
                "--box-pad-a", str(float(box_pad_a)),
                "--ionic-strength-m", str(float(ionic_m)),
                "--platform", plat_choice,
                "--md-ps", str(float(cplx_md_ps)),
                "--temperature-k", str(float(cplx_temp_k)),
                "--receptor-restraint-k", str(float(cplx_rest_k)),
                "--out-dir", str(md_out),
            ]
            if md_tag:
                cmd += ["--tag", md_tag]
            if amb_src.get("prepin") and amb_src.get("frcmod"):
                cmd += ["--prepin", str(amb_src["prepin"]), "--frcmod", str(amb_src["frcmod"])]
                if amb_src.get("gaff2"):
                    cmd += ["--gaff2-frcmod", str(amb_src["gaff2"])]
            elif up_pre_txt and up_frc_txt:
                p_f = md_out / "in.prepin"; p_f.write_text(up_pre_txt, encoding="utf-8")
                f_f = md_out / "in_amber.frcmod"; f_f.write_text(up_frc_txt, encoding="utf-8")
                cmd += ["--prepin", str(p_f), "--frcmod", str(f_f)]
                if up_gaff_txt:
                    g_f = md_out / "in_gaff2.frcmod"; g_f.write_text(up_gaff_txt, encoding="utf-8")
                    cmd += ["--gaff2-frcmod", str(g_f)]
            _append_extra_ncaa_local_flags(cmd, extra_amb_keys, amber_sources, kind="amber", primary_tag=md_tag)

            meta = {"mode": "local", "out_dir": str(md_out), "tag": md_tag, "pre_md_pdb_text": md_complex_pdb_text}
            ljid = LOCAL_JOBS.start("step5", f"Step 5 {solv_btn_tag} MD ({cplx_md_ps} ps)", [(f"openmm_{solvent_model}", cmd)], ROOT, meta=meta)
            launch_step_job("step5", "local", ljid, f"Step 5 {solv_btn_tag} MD ({cplx_md_ps} ps)", meta=meta)

    mres_cur = st.session_state.get("complex_md_result")
    mpdb_cur = st.session_state.get("complex_md_pdb_choices") or []
    if mres_cur:
        render_complex_md_dashboard(
            mres_cur,
            mpdb_cur,
            ncaa_tag=st.session_state.get("complex_md_tag"),
            key_prefix="cplxmd",
            standalone_script_text=st.session_state.get("complex_md_script_text"),
            remote_job_id=st.session_state.get("complex_md_remote_job_id"),
            local_out_dir=st.session_state.get("complex_md_local_dir"),
        )


# --------------------------------------------------------------------------- #
# Page 3: Published ncAA Library
# --------------------------------------------------------------------------- #
elif page == "📦 Published ncAA Library":
    st.title("📦 Published ncAA Parameter Sets")
    if not TAGS:
        st.info("No published parameter sets found under `params/ncaa/`. Run the Parameterization Workbench to publish verified ncAAs.")
        st.stop()

    tag = st.selectbox("Parameter set", [t.name for t in TAGS], index=0)
    tdir = ROOT / "params" / "ncaa" / tag
    manifest = json.loads(read_text(str(tdir / "manifest.json")))
    validation = json.loads(read_text(str(tdir / "validation.json"))) if (tdir / "validation.json").exists() else {}
    conformers_path = tdir / "conformer_summary.csv"

    cfg = manifest.get("config", {})
    schema_v = manifest.get("schema_version", 1)
    charge_val = validation.get("expected_charge", cfg.get("charge", 0))

    st.markdown(f"### {tag}")
    schema_cls = "badge badge-ok" if schema_v >= 2 else "badge badge-warn"
    st.markdown(
        f'<span class="badge">ff14SB / GAFF2</span>'
        f'<span class="badge">Ac–{tag}–NMe capped RESP</span>'
        f'<span class="badge">{cfg.get("chirality", "?")} chirality</span>'
        f'<span class="badge">charge {int(charge_val):+d}</span>'
        f'<span class="{schema_cls}">schema v{schema_v}</span>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Atoms", validation.get("params_natoms", "–"))
    m2.metric("Rotatable χ", validation.get("params_nchis", "–"))
    m3.metric("Prepin charge sum", f"{validation.get('prepin_charge_sum', 0):+.4f}")
    m4.metric("Max Δq (params vs prepin)", f"{validation.get('params_vs_prepin_max_dq', 0):.4f}")

    gates = evaluate_published_gates(tdir, validation, manifest)
    gate_rows = [
        {"Gate": name, "Status": "✅ Pass" if ok is True else ("⚠️ Skipped" if ok is None else "❌ Fail"), "Detail": detail}
        for name, ok, detail in gates
    ]
    st.dataframe(pd.DataFrame(gate_rows), hide_index=True, use_container_width=True)

    tabs = st.tabs(["Summary", "Conformers", "Files", "Validation & manifest"])
    with tabs[0]:
        left, right = st.columns([1.05, 1])
        with left:
            readme = tdir / "README.md"
            if readme.exists():
                st.markdown(read_text(str(readme)))
        with right:
            sdf_p = tdir / f"{tag}.sdf"
            if sdf_p.exists():
                img_bytes = render_mol_2d_from_file(str(sdf_p), remove_hs=True)
                if img_bytes is not None:
                    st.image(img_bytes, caption=f"{tag} capped dipeptide (RDKit 2D, Compute2DCoords)")
                else:
                    st.info("RDKit 2D rendering unavailable.")

    with tabs[1]:
        if conformers_path.exists():
            try:
                df = pd.read_csv(conformers_path)
                show = df.copy()
                if "Filename" in show:
                    show["Filename"] = show["Filename"].astype(str).str.split("/").str[-1]
                st.dataframe(show, hide_index=True, use_container_width=True)
                if {"Rank", "Boltzmann_Probability"}.issubset(df.columns):
                    chart = df.sort_values("Rank").set_index("Rank")["Boltzmann_Probability"]
                    st.bar_chart(chart)
                download_button(conformers_path, "Download conformer_summary.csv")
            except Exception as exc:
                st.error(f"Could not read conformer_summary.csv: {exc}")
        else:
            st.info("No conformer summary found.")

    with tabs[2]:
        key_files = [
            f"{tag}.params",
            f"{tag}_rotamers.pdb",
            f"{tag}_amber.prepin",
            f"{tag}_amber.frcmod",
            f"{tag}_gaff2.frcmod",
            f"{tag}.sdf",
            f"{tag}.pdb",
        ]
        available = [tdir / name for name in key_files if (tdir / name).exists()]
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.markdown("**Download**")
            for path in available:
                download_button(path, key=f"ncaa-dl-{tag}-{path.name}")
        with c2:
            if available:
                selected = st.selectbox("Preview", [p.name for p in available])
                st.code(read_text(str(tdir / selected)), language="text", line_numbers=True)

    with tabs[3]:
        st.markdown("**Validation report**")
        st.json(validation, expanded=False)
        st.markdown("**Manifest**")
        st.json(manifest, expanded=False)


# --------------------------------------------------------------------------- #
# Reference: 3D Molecule Viewer (Published + Uploaded)
# --------------------------------------------------------------------------- #
elif page == "🔬 3D Molecule Viewer":
    st.title("🔬 Molecule Viewer")
    view_src = st.radio("Structure source", ["Published ncAA Library", "Upload .sdf / .pdb / .xyz"], horizontal=True)

    if view_src == "Upload .sdf / .pdb / .xyz":
        up = st.file_uploader("Upload 3D structure", type=["sdf", "pdb", "xyz"])
        if up is not None:
            txt = up.getvalue().decode("utf-8", errors="replace")
            fmt = Path(up.name).suffix.lstrip(".").lower()
            render_mol_3d(txt, fmt, height=520, peptide_style=(fmt == "pdb"))
    else:
        if not TAGS:
            st.info("No published parameter sets found under `params/ncaa/`.")
            st.stop()
        tag = st.selectbox("Parameter set", [t.name for t in TAGS], index=0)
        tdir = ROOT / "params" / "ncaa" / tag

        structures: list[tuple[str, Path, str]] = []
        for name, label, fmt in [
            (f"{tag}.sdf", f"{tag} capped residue (SDF)", "sdf"),
            (f"{tag}.pdb", f"{tag} residue template (PDB)", "pdb"),
            (f"{tag}_rotamers.pdb", f"{tag} PDB rotamers", "pdb"),
        ]:
            if (tdir / name).exists():
                structures.append((label, tdir / name, fmt))
        if (tdir / "qm").is_dir():
            for xyz in sorted((tdir / "qm").glob("*.opt.xyz")):
                structures.append((f"QM optimized · {xyz.name}", xyz, "xyz"))

        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("Interactive 3D")
            if structures:
                choice = st.selectbox("Structure", [s[0] for s in structures])
                _, path, fmt = next(s for s in structures if s[0] == choice)
                render_mol_3d(read_text(str(path)), fmt)
                download_button(path, key=f"mol-dl-{tag}-{path.name}")
            else:
                st.info("No structures available.")
        with right:
            st.subheader("2D depiction")
            sdf_p = tdir / f"{tag}.sdf"
            if sdf_p.exists():
                img_bytes = render_mol_2d_from_file(str(sdf_p), remove_hs=True)
                if img_bytes is not None:
                    st.image(img_bytes, caption=f"{tag} (RDKit 2D)")
                else:
                    st.info("RDKit 2D depiction unavailable.")


# --------------------------------------------------------------------------- #
# Page 5: Overview & Capabilities
# --------------------------------------------------------------------------- #
elif page == "🏠 Overview & Capabilities":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">General ncAA Platform · PyRosetta · AmberTools · Psi4 · OpenMM</div>
          <h1>Rosetta-ncAA-MD-Streamlit</h1>
          <p>Residue-agnostic parameterization and validation pipeline turning arbitrary
          non-canonical amino acids into verified Rosetta polymer <code>.params</code>
          (with <code>PDB_ROTAMERS</code> / chemistry auditing) and <code>ff14SB</code>-safe
          AMBER <code>.prepin</code>/<code>.frcmod</code> files.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_runtime_strip(RUNTIME)

    notebook_count = len([f for f in ALL_FILES if f.suffix == ".ipynb"])
    doc_count = len([f for f in ALL_FILES if f.parts and f.parts[0] == "docs"])
    qm_count = total_qm_conformers(TAGS)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Published ncAA sets", len(TAGS))
    c2.metric("Optimized QM conformers", qm_count)
    c3.metric("Notebooks", notebook_count)
    c4.metric("Docs & Audits", doc_count)

    st.subheader("Runtime Modes (Local · Split Cloud+Worker · Cloud Light)")
    arch_df = pd.DataFrame([
        {
            "Mode": "1. Split Mode — Streamlit Cloud UI + Mac/Ubuntu Compute Worker",
            "Engines": "Cloud UI (RDKit/py3Dmol) ──HTTPS + Token──▶ Your Mac/Ubuntu (`rosetta` + `ncaa-qm`)",
            "Live GUI Capabilities": "Use your public Streamlit Cloud URL while your Mac/Ubuntu executes all 8 parameterization stages (PyRosetta + Psi4 + AmberTools) & live Linear/Cyclic FastRelax + OpenMM GBn2",
        },
        {
            "Mode": "2. Full Local / Server Mode (`streamlit run app.py` on Mac/Ubuntu)",
            "Engines": "RDKit + PyRosetta + Psi4 (`ncaa-qm`) + AmberTools + OpenMM",
            "Live GUI Capabilities": "All 8 parameterization stages + Live PyRosetta Linear/Cyclic FastRelax & OpenMM GBn2 Bench locally on localhost:8501",
        },
        {
            "Mode": "3. Cloud Light Mode (Streamlit Community Cloud standalone)",
            "Engines": "RDKit + py3Dmol + Pandas (pip-only Python 3.12)",
            "Live GUI Capabilities": "Live Preflight Gate + Live 3D Ace–ncAA–NMe build + MMFF94s/UFF minimization + ETKDGv3 conformer ensemble + PDB_ROTAMERS + ZIP export",
        },
    ])
    st.dataframe(arch_df, hide_index=True, use_container_width=True)

    st.subheader("Start Split Mode (Connect Streamlit Cloud to Your Mac / Ubuntu)")
    st.caption("Full guide, trade-offs, and tunnel troubleshooting: `cloud_local_split/guide/README.md`.")
    st.code(
        """# Terminal 1 — Start the token-protected compute worker (zero extra packages needed!)
conda activate rosetta
python scripts/ncaa/compute_server.py --port 8765
# (or: bash cloud_local_split/01_start_worker.sh)

# Terminal 2 — Open an HTTPS tunnel via Pinggy on SSH port 443 (zero install)
ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io
# (or: bash cloud_local_split/02_start_tunnel_pinggy.sh)

# Verify the tunnel URL, then paste URL + Bearer token into the sidebar
# under '🌐 Remote Compute Backend (Split Mode)':
curl -i https://<your-pinggy-url>/health""",
        language="bash",
    )

    st.subheader("ncAA Capability Matrix (General-First Architecture)")
    cap_df = pd.DataFrame([
        {"Class": "Class 1 — L/D α-AAs (neutral, aromatic, polar, branched)", "Preflight": "✅ Live", "Pipeline": "✅ Supported", "Notes": "CIP + 3D CORN chirality gate, minimized-geometry ICOOR, RDKit chemistry audit, PDB_ROTAMERS"},
        {"Class": "Class 1 — Charged α-AAs (+1/+2/-1/-2)", "Preflight": "✅ Live", "Pipeline": "✅ Supported", "Notes": "Auto-detected formal charge, charged RESP regex fix, exact integer charge balance"},
        {"Class": "Class 1 — Heavy halogens (I, Br, Cl, F) & B", "Preflight": "✅ Live", "Pipeline": "✅ Supported (auto basis/UFF)", "Notes": "Auto def2-SVP (ECP) for Z > 36; UFF fallback when MMFF94s unavailable (B)"},
        {"Class": "Class 1 — Saturated rings (cyclohexyl, piperidine)", "Preflight": "✅ Live", "Pipeline": "✅ Supported (PDB_ROTAMERS)", "Notes": "Multi-conformer PDB_ROTAMERS generated for ring puckers"},
        {"Class": "Class 2 — N-methylated / proline-like cyclic-N / Aib", "Preflight": "✅ Detected & gated", "Pipeline": "🚧 Phase 4 planned", "Notes": "Fails fast at preflight with explicit scaffold class; dedicated Class 2 handlers planned"},
        {"Class": "Class 3 — β/γ-AAs, peptoids, side-chain staples", "Preflight": "✅ Detected & gated", "Pipeline": "🚧 Phase 4 planned", "Notes": "Explicitly classified and blocked until dedicated backbone/bridge handlers land"},
        {"Class": "Unsupported elements (Se, metals) / multi-fragment salts", "Preflight": "🛑 Blocked early", "Pipeline": "🛑 Rejected at preflight", "Notes": "Prevents late Rosetta KeyError or corrupted RESP fits"},
    ])
    st.dataframe(cap_df, hide_index=True, use_container_width=True)

    st.subheader("Launch Locally with Full PyRosetta + Psi4 + AmberTools")
    st.code(
        """conda activate rosetta
pip install streamlit py3Dmol   # one-time if not yet in rosetta env
streamlit run app.py""",
        language="bash",
    )
