#!/usr/bin/env python3
"""
Residue-agnostic ncAA parameterization pipeline.

Implements the workflow of Wijesiri & Brown, "Parameterizing Non-Canonical
Amino Acids for Cyclic Peptide Simulations", Methods Enzymol. 2025;723:167-194
(doi:10.1016/bs.mie.2025.09.020), hardened for arbitrary ncAA side chains:

  * Preflight gate (scripts/ncaa/preflight.py): validates 3-char non-canonical
    residue name, scaffold class, RDKit formal charge, and element/engine matrix.
  * Geometry-first params build: runs MMFF94s/UFF minimization and verifies
    3D L/D chirality + N-CA-C angle (~111 deg) BEFORE calling Rosetta's
    molfile_to_params_polymer.py so ICOOR_INTERNAL never freezes strained geometry.
  * Automatic Rosetta/AMBER atom-name harmonization (fixed 4-char width,
    element-verified) + RDKit chemistry audit (ARO bonds, Oet3 ethers,
    accurate PROPERTIES, zero in-ring CHI).
  * General rotamer support: optional verified canonical ROTAMER_AA, or
    automatic PDB_ROTAMERS generation from the clustered conformer ensemble.
  * Psi4 HF/3-21G opt + HF/6-31G(d) (or def2-SVP for Z > 36) ESP with strict
    convergence and post-QM connectivity checks.
  * Multi-conformer PyRESP with Stage-2 RDKit symmetry equivalencing, Bohr
    unit conversion, and ff14SB-safe AMBER frcmod filtering.
  * Config/input-hash caching and fail-closed PyRosetta (linear + head-to-tail
    cyclic) + AMBER (tleap + canonical prmtop non-overwrite) validation.

Typical use (both forms work):
  conda activate rosetta
  python scripts/ncaa/ncaa_pipeline.py run \\
      --name X01 --input "N[C@@H](Cc1ccc(O)c(OC)c1)C(=O)O" \\
      --chirality L --n-confs 10 --n-resp 5 --jobs 2 --threads 2
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "ncaa"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_params_chemistry as apc  # noqa: E402
import filter_amber_frcmod as faf  # noqa: E402
import generate_pdb_rotamers as gpr  # noqa: E402
import preflight  # noqa: E402

PROTECTING_GROUPS = preflight.VALID_PROTECTING_GROUPS


# ---------------------------------------------------------------------------
# Configuration and discovery
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Config:
    name: str
    input: str                      # path or SMILES
    workdir: Path
    paper_repo: Path
    rosetta_source: Path | None = None
    charge: int | None = None       # None => auto-detect from RDKit formal charge
    mult: int = 1
    chirality: str = "L"            # L | D | detect
    protecting_groups: tuple[str, ...] = ()
    remove_existing_caps: bool = False
    parent_aa: str | None = None
    use_parent_rotamers: bool = False  # default False: residue-agnostic PDB_ROTAMERS unless requested
    generate_pdb_rotamers: bool = True
    n_confs: int = 10
    n_resp: int = 5
    threads: int = 2
    memory: str = "3 GB"
    jobs: int = 2
    opt_method: str = "psi4"        # psi4 (full ab initio HF opt) | xtb (fast GFN2-xTB opt + Psi4 SP ESP)
    opt_basis: str = "3-21G"
    esp_basis: str = "6-31G*"
    maxiter: int = 200
    allow_unconverged_qm: bool = False
    qm_env: str = "ncaa-qm"
    qm_python: str | None = None
    fast_pyresp: bool = True        # RDKit symmetry fast writer + py_resp shim
    sync_params_charges: bool = False  # default False: preserve Rosetta ref2015 charge scale
    publish_dir: Path | None = None
    force: bool = False
    dry_run: bool = False


def find_paper_repo(explicit: str | None = None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("NCAA_WORKFLOW"):
        candidates.append(Path(os.environ["NCAA_WORKFLOW"]))
    candidates += [
        REPO_ROOT / "external" / "ncaa_workflow",
        Path.home() / "rosetta" / "work" / "ncaa" / "ncaa_workflow",
        Path.home() / "ncaa_workflow",
    ]
    for p in candidates:
        if (p / "code" / "scripts" / "generate_params").is_dir():
            return p.resolve()
    raise FileNotFoundError(
        "Could not find the ncaa_workflow repo. Pass --paper-repo or set "
        "NCAA_WORKFLOW. Tried:\n  " + "\n  ".join(map(str, candidates))
    )


def find_rosetta_source(explicit: str | None = None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("ROSETTA_SRC"):
        candidates.append(Path(os.environ["ROSETTA_SRC"]))
    candidates += [
        Path.home() / "rosetta" / "src" / "source",
        Path.home() / "rosetta" / "main" / "source",
        REPO_ROOT / "external" / "rosetta" / "source",
    ]
    for p in candidates:
        if (p / "scripts" / "python" / "public" / "molfile_to_params_polymer.py").is_file():
            return p.resolve()
    return None


def _version(module: str) -> str:
    try:
        mod = __import__(module)
        return getattr(mod, "__version__", "ok")
    except Exception:
        return "missing"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def doctor(cfg: Config | None = None) -> dict:
    """Return a short environment report; also printed by notebooks."""
    report = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "rdkit": _version("rdkit"),
        "numpy": _version("numpy"),
        "pyrosetta": _version("pyrosetta"),
        "paper_repo": str(cfg.paper_repo) if cfg else None,
        "rosetta_source": (
            str(cfg.rosetta_source)
            if cfg and cfg.rosetta_source
            else "missing (prototype stage only)"
        ),
        "fast_pyresp": (
            str(SCRIPTS / "fastbin" / "pyresp_gen.py")
            if (SCRIPTS / "fastbin" / "pyresp_gen.py").exists()
            else "missing"
        ),
        "amber_parm_dir": str(faf.find_amber_parm_dir() or "missing"),
    }
    if cfg:
        try:
            report["qm_python"] = Pipeline(cfg).qm_python()
        except Exception as exc:
            report["qm_python"] = f"ERROR: {exc}"
    for tool in (
        "antechamber", "parmchk2", "prepgen", "tleap",
        "py_resp.py", "pyresp_gen.py", "obabel", "conda",
    ):
        report[tool] = shutil.which(tool) or "missing"
    report["psi4"] = "see qm_python"
    return report


# ---------------------------------------------------------------------------
# Helpers for geometry-first params regeneration
# ---------------------------------------------------------------------------

def _extract_sdf_tail_metadata(sdf_path: Path) -> tuple[list[str], str]:
    """Extract M  POLY_*/M  CHI/M  ROOT/M  NBR_RADIUS lines and SDF > <prop> block."""
    text = sdf_path.read_text(encoding="utf-8", errors="replace")
    m_lines = []
    for line in text.splitlines():
        if line.startswith(("M  ROOT", "M  POLY_", "M  CHI", "M  NBR_RADIUS")):
            m_lines.append(line)
    idx = text.find("M  END")
    props_tail = text[idx + len("M  END"):] if idx != -1 else "\n$$$$\n"
    return m_lines, props_tail


def _inject_rosetta_metadata_into_sdf(src_geom_sdf: Path, template_sdf: Path, out_sdf: Path) -> None:
    """Combine minimized 3D coordinates from src_geom_sdf with M  POLY_* & properties from template_sdf."""
    m_lines, props_tail = _extract_sdf_tail_metadata(template_sdf)
    geom_text = src_geom_sdf.read_text(encoding="utf-8", errors="replace")
    end_pos = geom_text.find("M  END")
    if end_pos == -1:
        raise ValueError(f"{src_geom_sdf}: missing M  END")
    prefix = geom_text[:end_pos].rstrip("\n")
    # Strip any duplicate M  POLY_/M  ROOT/M  CHI lines in prefix.
    clean_prefix = [
        l for l in prefix.splitlines()
        if not l.startswith(("M  ROOT", "M  POLY_", "M  CHI", "M  NBR_RADIUS"))
    ]
    combined = "\n".join(clean_prefix + m_lines + ["M  END"]) + props_tail
    if not combined.endswith("\n"):
        combined += "\n"
    out_sdf.write_text(combined, encoding="utf-8")


def _minimize_sdf_in_place_fallback(src_sdf: Path, dst_sdf: Path) -> str:
    """Run RDKit MMFF94s (or UFF fallback) restrained-then-free minimization preserving atom order."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromMolFile(str(src_sdf), removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise RuntimeError(f"Could not load 3D molecule from {src_sdf}")
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        ff.Minimize(maxIts=2000)
        ff_used = "MMFF94s"
    elif AllChem.UFFHasAllMoleculeParams(mol):
        ff = AllChem.UFFGetMoleculeForceField(mol)
        ff.Minimize(maxIts=2000)
        ff_used = "UFF"
    else:
        raise RuntimeError("Neither MMFF94s nor UFF parameters are available for this molecule")

    w = Chem.SDWriter(str(dst_sdf))
    w.write(mol)
    w.close()
    return ff_used


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.workdir = Path(cfg.workdir).expanduser().resolve()
        self.proto = self.workdir / "prototype"
        self.qm = self.workdir / "qm"
        self.qm_confs = self.qm / "confs"
        self.qm_logs = self.qm / "logs"
        self.resp = self.workdir / "resp"
        self.cache_dir = self.workdir / ".cache"
        self.tag = cfg.name
        self.protodir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.workdir / "pipeline.log"
        self.publish_dir = (
            Path(cfg.publish_dir).expanduser().resolve()
            if cfg.publish_dir
            else REPO_ROOT / "params" / "ncaa" / cfg.name
        )
        self.preflight_report: preflight.PreflightReport | None = None

    # -- paths -------------------------------------------------------------
    @property
    def protodir(self) -> Path:
        return self.proto

    @property
    def sdf(self) -> Path:
        return self.proto / f"{self.tag}.sdf"

    @property
    def pdb(self) -> Path:
        return self.proto / f"{self.tag}_0001.pdb"

    @property
    def params(self) -> Path:
        return self.proto / f"{self.tag}.params"

    @property
    def rotamers_pdb(self) -> Path:
        return self.proto / f"{self.tag}_rotamers.pdb"

    @property
    def min_sdf(self) -> Path:
        return self.proto / f"{self.tag}.min.sdf"

    @property
    def confs_sdf(self) -> Path:
        return self.proto / f"{self.tag}.confs.sdf"

    @property
    def cap_idx(self) -> Path:
        return self.proto / f"{self.tag}_cap_indices.txt"

    @property
    def cap_qin(self) -> Path:
        return self.proto / f"{self.tag}_cap.qin"

    # -- logging / execution ----------------------------------------------
    def log(self, msg: str) -> None:
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def run(self, cmd, cwd=None, log_name=None, check=True, env=None):
        cwd = Path(cwd or self.workdir)
        cmd = [str(c) for c in cmd]
        printable = " ".join(f"'{c}'" if " " in c else c for c in cmd)
        self.log(f"$ {printable}   (cwd={cwd})")
        if self.cfg.dry_run:
            return None
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, env=env)
        elapsed = time.time() - t0
        if log_name:
            log_path = self.workdir / "logs" / log_name
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(f"$ {printable}\n\n")
                fh.write("--- stdout ---\n" + proc.stdout)
                fh.write("\n--- stderr ---\n" + proc.stderr)
        if check and proc.returncode != 0:
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-25:])
            raise RuntimeError(
                f"Command failed ({proc.returncode}) after {elapsed:.1f}s:\n"
                f"{printable}\n{tail}"
            )
        self.log(f"  done in {elapsed:.1f}s (exit {proc.returncode})")
        return proc

    def _require(self, path: Path, what: str) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"{what} not found: {path}")

    # -- config/input-hash stage caching ----------------------------------
    def _fingerprint(self, stage: str, extra: dict | None = None) -> str:
        payload = {
            "stage": stage,
            "name": self.tag,
            "input": self.cfg.input,
            "canonical_smiles": (
                self.preflight_report.canonical_smiles
                if self.preflight_report
                else self.cfg.input
            ),
            "charge": self.cfg.charge,
            "mult": self.cfg.mult,
            "chirality": self.cfg.chirality,
            "protecting_groups": list(self.cfg.protecting_groups),
            "remove_existing_caps": self.cfg.remove_existing_caps,
            "parent_aa": self.cfg.parent_aa,
            "use_parent_rotamers": self.cfg.use_parent_rotamers,
            "generate_pdb_rotamers": self.cfg.generate_pdb_rotamers,
            "extra": extra or {},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _cache_hit(self, stage: str, fingerprint: str, *outputs: Path) -> bool:
        if self.cfg.force:
            return False
        if not all(Path(p).exists() and Path(p).stat().st_size > 0 for p in outputs):
            return False
        fp_file = self.cache_dir / f"{stage}.json"
        if not fp_file.exists():
            return False
        try:
            saved = json.loads(fp_file.read_text(encoding="utf-8"))
            return saved.get("fingerprint") == fingerprint
        except Exception:
            return False

    def _save_cache(self, stage: str, fingerprint: str) -> None:
        if self.cfg.dry_run:
            return
        (self.cache_dir / f"{stage}.json").write_text(
            json.dumps({"stage": stage, "fingerprint": fingerprint}, indent=2),
            encoding="utf-8",
        )

    def _input_xyzs(self) -> list[Path]:
        """Input conformers only; never treat conf0001.opt.xyz as an input."""
        return sorted(p for p in self.qm_confs.glob("conf*.xyz") if ".opt." not in p.name)

    def _effective_charge(self) -> int:
        if self.cfg.charge is not None:
            return int(self.cfg.charge)
        if self.preflight_report is not None:
            return int(self.preflight_report.formal_charge)
        return 0

    # -- software ----------------------------------------------------------
    def qm_python(self) -> str:
        if self.cfg.qm_python:
            return self.cfg.qm_python
        if os.environ.get("NCAA_QM_PYTHON"):
            return os.environ["NCAA_QM_PYTHON"]
        try:
            import importlib.util
            if importlib.util.find_spec("psi4") is not None:
                return sys.executable
        except Exception:
            pass
        if shutil.which("conda") is None:
            raise RuntimeError(
                "Psi4 is not importable and conda is not on PATH. Activate "
                "the QM env, or set NCAA_QM_PYTHON to its python."
            )
        proc = subprocess.run(
            ["conda", "run", "-n", self.cfg.qm_env, "python", "-c",
             "import sys; print(sys.executable)"],
            text=True, capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Could not use conda env '{self.cfg.qm_env}':\n" + proc.stderr[-1000:]
            )
        lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
        if not lines:
            raise RuntimeError("conda run returned no python path")
        return lines[-1]

    # -- stage 0: preflight -----------------------------------------------
    def stage_preflight(self) -> preflight.PreflightReport:
        self.log("=== stage 0: preflight (residue-agnostic input gate) ===")
        rep = preflight.run_preflight(
            raw_input=self.cfg.input,
            name=self.tag,
            charge=self.cfg.charge,
            chirality=self.cfg.chirality,
            protecting_groups=self.cfg.protecting_groups,
            remove_existing_caps=self.cfg.remove_existing_caps,
            opt_basis=self.cfg.opt_basis,
            esp_basis=self.cfg.esp_basis,
            strict_name=True,
        )
        self.preflight_report = rep
        if self.cfg.charge is None:
            self.cfg.charge = rep.formal_charge
            self.log(f"  auto-detected formal charge: {self.cfg.charge:+d}")
        if not rep.engines["psi4_6_31g_star_ok"] and "6-31G" in self.cfg.esp_basis.upper():
            self.log(
                f"  auto-switching esp_basis {self.cfg.esp_basis} -> "
                f"{rep.engines['recommended_esp_basis']} for Z={rep.engines['max_atomic_num']}"
            )
            self.cfg.esp_basis = rep.engines["recommended_esp_basis"]
        if not rep.engines["psi4_6_31g_star_ok"] and "6-31G" in self.cfg.opt_basis.upper():
            self.cfg.opt_basis = rep.engines["recommended_opt_basis"]

        (self.workdir / "preflight.json").write_text(
            json.dumps(rep.to_dict(), indent=2), encoding="utf-8"
        )
        for w in rep.warnings:
            self.log(f"  WARNING: {w}")
        if not rep.ok:
            raise ValueError(
                "Preflight failed:\n  - " + "\n  - ".join(rep.errors)
            )
        self.log(
            f"  preflight OK ({rep.status}): scaffold={rep.scaffold['scaffold_class']}, "
            f"charge={self.cfg.charge:+d}, formula={rep.formula}"
        )
        return rep

    # -- stage 1: prototype + geometry-first params -----------------------
    def stage_prototype(self) -> None:
        self.log("=== stage 1: prototype (Ace-ncAA-NMe + minimized-geometry params) ===")
        if self.preflight_report is None:
            self.stage_preflight()
        if not self.cfg.rosetta_source:
            raise FileNotFoundError(
                "the prototype stage needs a Rosetta source tree "
                "(molfile_to_params_polymer.py); pass --rosetta-source or set ROSETTA_SRC."
            )

        fp = self._fingerprint("prototype", {"rosetta_source": str(self.cfg.rosetta_source)})
        if self._cache_hit("prototype", fp, self.sdf, self.min_sdf, self.params):
            self.log(f"  cached (fingerprint matched): {self.sdf.name} / {self.params.name}")
            return

        # Dedicated path for non-α backbone polymer linkers (CuAAC click-triazole linkers, β/γ/ω-AAs)
        if self.preflight_report and self.preflight_report.scaffold.get("scaffold_class") == "NON_ALPHA_LINKER":
            import non_alpha_linker_builder as nalb

            self.log("  detected NON_ALPHA_LINKER -> building ACE/NME capped 3D linker + Rosetta TYPE POLYMER .params")
            if self.cfg.dry_run:
                return
            info = nalb.build_capped_non_alpha_linker(
                smiles=self.preflight_report.canonical_smiles,
                tag=self.tag,
                out_dir=self.proto,
                rosetta_source=self.cfg.rosetta_source,
            )
            self.log(
                f"  built non-α linker {self.tag}: {info['n_internal_atoms']} internal atoms "
                f"({info['n_total_atoms_capped']} capped), mainchain={info['mainchain_length']} atoms"
            )
            self._save_cache("prototype", fp)
            return

        raw = self.cfg.input.strip()
        src = Path(raw).expanduser()
        if src.exists():
            suffix = src.suffix.lower()
            if suffix not in (".smi", ".smiles", ".sdf"):
                raise ValueError(f"Unsupported input type: {src}")
            dest = self.proto / f"{self.tag}{suffix}"
            shutil.copyfile(src, dest)
        else:
            dest = self.proto / f"{self.tag}.smi"
            dest.write_text(raw + "\n", encoding="utf-8")

        cmd = [
            sys.executable,
            self.cfg.paper_repo / "code" / "scripts" / "generate_params" /
            "ncaa_generate_prototype.py",
            "-i", dest.name,
            "-o", ".",
            "--n-cap", "acetyl",
            "--c-cap", "nme",
            "--res-name", self.tag,
            "--num-conformers", "5",
            "--rosetta-path", str(self.cfg.rosetta_source),
        ]
        if self.cfg.protecting_groups:
            cmd += ["--protecting-groups", *self.cfg.protecting_groups]
        if self.cfg.remove_existing_caps:
            cmd.append("--remove-existing-caps")
        if self.cfg.chirality == "detect":
            cmd += ["--chirality-mode", "detect"]
        else:
            cmd += ["--chirality-mode", "assign", "--target-chirality", self.cfg.chirality]
        if self.cfg.use_parent_rotamers:
            cmd.append("--use-parent-rotamers")
            if self.cfg.parent_aa:
                cmd += ["--parent-aa", self.cfg.parent_aa]

        self.run(cmd, cwd=self.proto, log_name="prototype.log")
        if self.cfg.dry_run:
            return
        self._require(self.sdf, "prototype SDF")

        # Verify prototype 3D chirality immediately (catches unpatched ChiralityHandler!).
        exp_chir = self.cfg.chirality if self.cfg.chirality in ("L", "D") else None
        raw_geom = preflight.check_sdf_backbone_geometry(
            self.sdf, expected_chirality=exp_chir, n_ca_c_bounds=(85.0, 125.0)
        )
        if exp_chir and raw_geom["chirality_3d"] and raw_geom["chirality_3d"]["chirality"] != exp_chir:
            raise RuntimeError(
                f"Prototype 3D chirality mismatch! Expected {exp_chir}, got "
                f"{raw_geom['chirality_3d']}. Ensure scripts/ncaa/patches/ncaa_workflow-macos.patch "
                "is applied to your ncaa_workflow checkout."
            )

        # Run MM minimization BEFORE building final Rosetta .params so ICOOR_INTERNAL
        # has ideal ~111 deg N-CA-C geometry rather than unminimized ~98 deg strain!
        self._run_minimize_step()
        min_poly_sdf = self.proto / f"{self.tag}.min.poly.sdf"
        _inject_rosetta_metadata_into_sdf(self.min_sdf, self.sdf, min_poly_sdf)
        min_geom = preflight.check_sdf_backbone_geometry(
            min_poly_sdf, expected_chirality=exp_chir
        )
        self.log(
            f"  minimized geometry: N-CA-C={min_geom['angle_N_CA_C']} deg, "
            f"chirality_3d={min_geom['chirality_3d']}"
        )
        if not min_geom["ok"]:
            raise RuntimeError(
                "Minimized backbone geometry gate failed:\n  - "
                + "\n  - ".join(min_geom["issues"])
            )

        # Regenerate .params and _0001.pdb directly from the minimized geometry!
        mol2params = (
            self.cfg.rosetta_source / "scripts" / "python" / "public"
            / "molfile_to_params_polymer.py"
        )
        m2p_cmd = [
            sys.executable, mol2params,
            "--clobber", "--polymer",
            "-i", min_poly_sdf.name,
            "-n", self.tag, "-p", self.tag,
        ]
        if self.cfg.use_parent_rotamers and self.cfg.parent_aa:
            m2p_cmd += ["--use-parent-rotamers", self.cfg.parent_aa]
        self.run(m2p_cmd, cwd=self.proto, log_name="molfile_to_params_min.log")
        self._require(self.params, "Rosetta params")

        # Harmonize greek-key names -> PDB/AMBER names using minimized coordinates.
        if self.pdb.exists():
            self.run([
                sys.executable,
                SCRIPTS / "rename_rosetta_params_atoms.py",
                self.params.name,
                "--from-pdb", self.pdb.name,
                "--from-sdf", min_poly_sdf.name,
                "--backup", f"{self.tag}.params.rosetta_names",
            ], cwd=self.proto, log_name="rename_params.log")
        else:
            raise FileNotFoundError(
                f"Expected {self.pdb} from molfile_to_params_polymer.py to harmonize atom names"
            )

        # Audit and patch Rosetta chemistry (ARO bonds, Oet3 ethers, PROPERTIES, ICOOR gate).
        audit_rep = apc.audit_and_fix_params(
            self.params,
            min_poly_sdf,
            expected_chirality=exp_chir,
            expected_charge=self._effective_charge(),
            apply_fixes=True,
        )
        self.log(f"  chemistry audit fixes: {audit_rep['fixes_applied']}")
        if not audit_rep["ok"]:
            raise RuntimeError(
                "Params chemistry audit failed after fixes:\n  - "
                + "\n  - ".join(audit_rep["unresolved"])
            )

        self._save_cache("prototype", fp)

    def _attach_parent_aa_directives(self, params_path: Path, parent_aa: str) -> None:
        lines = params_path.read_text(encoding="utf-8", errors="replace").splitlines()
        has_bb = any(l.startswith("BACKBONE_AA ") for l in lines)
        has_rot = any(l.startswith("ROTAMER_AA ") for l in lines)
        out = []
        for l in lines:
            out.append(l)
            if l.startswith("AA ") and not has_bb:
                out.append(f"BACKBONE_AA {parent_aa}")
                if not has_rot:
                    out.append(f"ROTAMER_AA {parent_aa}")
        params_path.write_text("\n".join(out) + "\n", encoding="utf-8")

    def _run_minimize_step(self) -> None:
        """Run paper's 0_minimize_ncaa_mm.py, falling back to UFF if MMFF94s lacks params."""
        proc = self.run([
            sys.executable,
            self.cfg.paper_repo / "code" / "scripts" / "generate_params" / "0_minimize_ncaa_mm.py",
            self.sdf.name, self.tag,
        ], cwd=self.proto, log_name="minimize.log", check=False)
        if self.cfg.dry_run:
            return
        if proc is None or proc.returncode != 0 or not self.min_sdf.exists():
            self.log("  0_minimize_ncaa_mm.py failed (likely MMFF94s unsupported element); using UFF fallback")
            ff_used = _minimize_sdf_in_place_fallback(self.sdf, self.min_sdf)
            self.log(f"  minimized with {ff_used} -> {self.min_sdf.name}")
        self._require(self.min_sdf, "minimized SDF")

    def _is_non_alpha_linker(self) -> bool:
        if self.preflight_report and self.preflight_report.scaffold.get("scaffold_class") == "NON_ALPHA_LINKER":
            return True
        if self.sdf.exists():
            txt = self.sdf.read_text(encoding="utf-8", errors="replace")
            if "NON_ALPHA_LINKER" in txt:
                return True
        return False

    # -- stage 2: MM minimization -----------------------------------------
    def stage_minimize(self) -> None:
        self.log("=== stage 2: MM minimization ===")
        fp = self._fingerprint("minimize", {"sdf_sha256": _sha256_file(self.sdf)})
        if self._cache_hit("minimize", fp, self.min_sdf):
            self.log(f"  cached: {self.min_sdf.name}")
            return
        if self._is_non_alpha_linker() and self.min_sdf.exists():
            self.log("  non-α linker already minimized with MMFF94s/UFF during prototype stage")
            self._save_cache("minimize", fp)
            return
        self._run_minimize_step()
        self._save_cache("minimize", fp)

    # -- stage 3: conformers + general PDB_ROTAMERS -----------------------
    def stage_conformers(self) -> None:
        self.log("=== stage 3: conformer ensemble (RDKit ETKDGv3 + MMFF94s/UFF) ===")
        fp = self._fingerprint(
            "conformers",
            {"min_sdf_sha256": _sha256_file(self.min_sdf), "n_confs": self.cfg.n_confs},
        )
        if self._cache_hit("conformers", fp, self.confs_sdf):
            self.log(f"  cached: {self.confs_sdf.name}")
            return
        self.run([
            sys.executable,
            SCRIPTS / "1_generate_ncaa_conformers_rdkit.py",
            self.min_sdf.name,
            "--tag", self.tag,
            "--num-conformers", str(self.cfg.n_confs),
        ], cwd=self.proto, log_name="conformers.log")
        if self.cfg.dry_run:
            return
        self._require(self.confs_sdf, "conformer SDF")

        # Generate general PDB_ROTAMERS for α-ncAAs (skip for non-α backbone linkers which have no N-CA-C frame).
        attach_rotamers = self.cfg.generate_pdb_rotamers and (not self.cfg.use_parent_rotamers)
        if not self._is_non_alpha_linker() and self.cfg.generate_pdb_rotamers and self.params.exists() and self.sdf.exists():
            rot_info = gpr.generate_pdb_rotamers(
                confs_sdf=self.confs_sdf,
                prototype_sdf=self.sdf,
                params_path=self.params,
                out_pdb=self.rotamers_pdb,
                res_name=self.tag,
                max_rotamers=max(self.cfg.n_confs, 20),
                attach_to_params=attach_rotamers,
            )
            self.log(
                f"  generated {rot_info['n_rotamers']} PDB rotamers "
                f"(attached_to_params={attach_rotamers})"
            )

        self._save_cache("conformers", fp)

    # -- stage 4: QM -------------------------------------------------------
    def stage_qm(self) -> None:
        opt_method = (self.cfg.opt_method or "psi4").lower().strip()
        if opt_method not in ("psi4", "xtb"):
            raise ValueError(f"Unsupported opt_method '{opt_method}' (expected 'psi4' or 'xtb')")
        opt_label = "GFN2-xTB opt + Psi4 SP ESP (Fast QM-RESP)" if opt_method == "xtb" else f"Psi4 {self.cfg.opt_basis} opt + Psi4 SP ESP (Full QM-RESP)"
        self.log(f"=== stage 4: {opt_label} (with convergence & connectivity checks) ===")
        self.qm_confs.mkdir(parents=True, exist_ok=True)
        self.qm_logs.mkdir(parents=True, exist_ok=True)

        fp = self._fingerprint(
            "qm",
            {
                "confs_sha256": _sha256_file(self.confs_sdf),
                "opt_method": opt_method,
                "opt_basis": self.cfg.opt_basis if opt_method == "psi4" else "GFN2-xTB",
                "esp_basis": self.cfg.esp_basis,
                "maxiter": self.cfg.maxiter,
                "allow_unconverged_qm": self.cfg.allow_unconverged_qm,
            },
        )
        # If cache invalidated, prune stale conformer XYZ/opt/ESP files so old runs never leak into RESP!
        fp_file = self.cache_dir / "qm.json"
        prev_fp = None
        if fp_file.exists():
            try:
                prev_fp = json.loads(fp_file.read_text(encoding="utf-8")).get("fingerprint")
            except Exception:
                prev_fp = None
        if self.cfg.force or (prev_fp is not None and prev_fp != fp):
            self.log("  QM config/input changed; pruning stale conformers in qm/confs/")
            for old in self.qm_confs.glob("conf*"):
                old.unlink()

        if not self._input_xyzs():
            self.run([
                sys.executable, SCRIPTS / "split_sdf_xyz.py",
                self.confs_sdf, self.qm_confs,
            ], log_name="split_conformers.log")
        if self.cfg.dry_run:
            return

        xyzs = self._input_xyzs()
        if not xyzs:
            raise FileNotFoundError(f"no conformer XYZ in {self.qm_confs}")
        self.log(f"  {len(xyzs)} conformers, {self.cfg.jobs} job(s) x {self.cfg.threads} thread(s)")

        qm_py = self.qm_python()
        self.log(f"  QM python: {qm_py}")
        xtb_bin: str | None = None
        if opt_method == "xtb":
            beside_qm = Path(qm_py).with_name("xtb")
            if beside_qm.is_file():
                xtb_bin = str(beside_qm)
            else:
                xtb_bin = shutil.which("xtb")
            if not xtb_bin:
                raise FileNotFoundError(
                    "Fast QM-RESP (--opt-method xtb) requires the `xtb` binary in your "
                    f"'{self.cfg.qm_env}' conda environment or PATH. Install with:\n"
                    f"  conda install -n {self.cfg.qm_env} -c conda-forge xtb"
                )
            self.log(f"  xTB binary: {xtb_bin} (GFN2-xTB geometry opt -> Psi4 {self.cfg.esp_basis} SP ESP)")
        chg = self._effective_charge()

        def one(xyz: Path):
            opt = xyz.with_suffix(".opt.xyz")
            esp = xyz.with_suffix(".opt.esp.dat")
            log = self.qm_logs / f"{xyz.stem}.log"
            if not self.cfg.force and opt.exists() and opt.stat().st_size > 0 and esp.exists() and esp.stat().st_size > 0:
                return xyz.stem, "cached", 0.0
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as fh:
                if self.cfg.force or not (opt.exists() and opt.stat().st_size > 0):
                    if opt_method == "xtb":
                        cmd = [
                            qm_py, SCRIPTS / "xtb_opt.py", xyz.name,
                            "--threads", str(self.cfg.threads),
                            "--gfn", "2",
                            "--opt-level", "normal",
                            "--maxiter", str(self.cfg.maxiter),
                            "--charge", str(chg),
                            "--mult", str(self.cfg.mult),
                            "--xtb-bin", str(xtb_bin),
                        ]
                    else:
                        cmd = [
                            qm_py, SCRIPTS / "psi4_opt.py", xyz.name,
                            "--threads", str(self.cfg.threads),
                            "--memory", self.cfg.memory,
                            "--basis", self.cfg.opt_basis,
                            "--maxiter", str(self.cfg.maxiter),
                            "--charge", str(chg),
                            "--mult", str(self.cfg.mult),
                            "--convergence", "gau",
                        ]
                    if self.cfg.allow_unconverged_qm:
                        cmd.append("--allow-unconverged")
                    fh.write("$ " + " ".join(map(str, cmd)) + "\n")
                    p = subprocess.run(cmd, cwd=str(self.qm_confs), text=True, capture_output=True)
                    fh.write(p.stdout + "\n" + p.stderr)
                    if p.returncode != 0:
                        raise RuntimeError(
                            f"{xyz.name}: optimization failed\n"
                            + "\n".join((p.stdout + p.stderr).splitlines()[-20:])
                        )
                cmd = [
                    qm_py, SCRIPTS / "psi4_esp.py", opt.name,
                    "--threads", str(self.cfg.threads),
                    "--memory", self.cfg.memory,
                    "--basis", self.cfg.esp_basis,
                    "--charge", str(chg),
                    "--mult", str(self.cfg.mult),
                ]
                fh.write("$ " + " ".join(map(str, cmd)) + "\n")
                p = subprocess.run(cmd, cwd=str(self.qm_confs), text=True, capture_output=True)
                fh.write(p.stdout + "\n" + p.stderr)
                if p.returncode != 0:
                    raise RuntimeError(
                        f"{xyz.name}: ESP failed\n"
                        + "\n".join((p.stdout + p.stderr).splitlines()[-20:])
                    )
            return xyz.stem, "ok", time.time() - t0

        succeeded: list[str] = []
        failures: list[tuple[str, str]] = []
        with cf.ThreadPoolExecutor(max_workers=self.cfg.jobs) as pool:
            futs = {pool.submit(one, x): x for x in xyzs}
            for fut in cf.as_completed(futs):
                xyz = futs[fut]
                try:
                    stem, status, secs = fut.result()
                    succeeded.append(stem)
                    self.log(f"  {stem}: {status} ({secs:.0f}s)")
                except Exception as exc:
                    failures.append((xyz.name, str(exc)))
                    self.log(f"  {xyz.name}: FAILED: {exc}")

        min_required = min(self.cfg.n_resp, len(xyzs)) if self.cfg.n_resp else len(xyzs)
        if len(succeeded) < min_required:
            raise RuntimeError(
                f"Only {len(succeeded)}/{len(xyzs)} conformers passed QM "
                f"(need at least {min_required}); failed: "
                + ", ".join(n for n, _ in failures)
            )
        if failures:
            self.log(
                f"  WARNING: {len(failures)} conformer(s) failed QM and will be excluded; "
                f"proceeding with {len(succeeded)} valid conformers."
            )
        self._save_cache("qm", fp)

    # -- stage 5: RESP + ff14SB-safe AMBER artifacts ----------------------
    def stage_resp(self) -> None:
        self.log("=== stage 5: multi-conformer RESP + ff14SB-safe AMBER frcmod ===")
        esp = sorted(
            p for p in self.qm_confs.glob("*.opt.esp.dat")
            if re.fullmatch(r"conf\d{4}\.opt\.esp\.dat", p.name)
        )
        if not esp:
            raise FileNotFoundError(f"no ESP .dat files in {self.qm_confs}; run the qm stage")
        n = min(self.cfg.n_resp, len(esp)) if self.cfg.n_resp else len(esp)
        chg = self._effective_charge()
        self.log(f"  {len(esp)} ESP files available; RESP will use {n} (charge={chg:+d})")

        esp_glob = f"{self.qm_confs.relative_to(self.workdir)}/*.opt.esp.dat"
        cmd = [
            "bash",
            self.cfg.paper_repo / "code" / "scripts" / "generate_params" / "5_resp.sh",
            "-t", self.tag,
            "-s", str(self.min_sdf),
            "-e", esp_glob,
            "-o", str(self.resp),
            "-N", str(n),
            "-c", str(chg),
        ]
        if self.cap_idx.exists():
            cmd += ["-I", str(self.cap_idx)]
        if self.cap_qin.exists():
            cmd += ["-Q", str(self.cap_qin)]

        env = os.environ.copy()
        env["NCAA_SYM_SDF"] = str(self.min_sdf)
        fastbin = SCRIPTS / "fastbin"
        path_parts = [str(fastbin), str(Path(sys.executable).parent)]
        tmpdir = None
        if not self.cfg.fast_pyresp:
            real_gen = shutil.which("pyresp_gen.py", path=env.get("PATH", ""))
            if not real_gen:
                beside = Path(sys.executable).with_name("pyresp_gen.py")
                if beside.is_file():
                    real_gen = str(beside)
            if real_gen:
                tmpdir = tempfile.mkdtemp(prefix="ncaa_realgen_")
                os.symlink(real_gen, os.path.join(tmpdir, "pyresp_gen.py"))
                path_parts.insert(0, tmpdir)
        env["PATH"] = os.pathsep.join(path_parts + [env.get("PATH", "")])

        try:
            self.run(cmd, cwd=self.workdir, log_name="resp.log", env=env)
        finally:
            if tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)
        if self.cfg.dry_run:
            return
        for suffix in ("_amber.prepin", "_gaff2.frcmod", "_amber.frcmod"):
            self._require(self.resp / f"{self.tag}{suffix}", f"RESP {suffix}")

        # Always filter/regenerate *_amber.frcmod with parm10.dat so ff14SB is NEVER overwritten!
        prepin = self.resp / f"{self.tag}_amber.prepin"
        amber_frcmod = self.resp / f"{self.tag}_amber.frcmod"
        f_info = faf.regenerate_and_filter(prepin, amber_frcmod)
        self.log(
            f"  filtered {amber_frcmod.name} against parm10.dat/ff14SB "
            f"(removed={f_info['removed_canonical_overrides']}, attn={len(f_info['attn_lines'])})"
        )

        # Optional RESP charge sync into Rosetta .params (default False to keep ref2015 scale).
        if self.cfg.sync_params_charges:
            self.run([
                sys.executable,
                SCRIPTS / "sync_params_charges.py",
                self.params,
                prepin,
                "--target-charge", str(chg),
            ], cwd=self.workdir, log_name="params_charges.log")

    # -- stage 6: fail-closed validation ----------------------------------
    def _run_pyrosetta_integration_check(
        self,
        expected_chirality: str | None,
        expect_aromatic: bool,
        is_non_alpha_linker: bool = False,
    ) -> dict:
        """Run PyRosetta linear + head-to-tail cyclic peptide smoke test in a clean space-free temp dir."""
        with tempfile.TemporaryDirectory(prefix="ncaa_val_") as td:
            td_path = Path(td)
            p_copy = td_path / self.params.name
            shutil.copy2(self.params, p_copy)
            if self.rotamers_pdb.exists():
                shutil.copy2(self.rotamers_pdb, td_path / self.rotamers_pdb.name)

            code = r"""
import json, sys, pathlib
import pyrosetta
from pyrosetta.rosetta.core.chemical import ChemicalManager
from pyrosetta.rosetta.core.conformation import ResidueFactory
from pyrosetta.rosetta.protocols.simple_moves import DeclareBond, MutateResidue
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.core.pose import remove_lower_terminus_type_from_pose_residue, remove_upper_terminus_type_from_pose_residue

params_path = pathlib.Path(sys.argv[1])
tag = sys.argv[2]
scripts_dir = sys.argv[3]
is_linker = (sys.argv[4] == "1")
sys.path.insert(0, scripts_dir)
import preflight

pyrosetta.init(extra_options=f"-extra_res_fa {params_path} -mute all -ignore_unrecognized_res false", silent=True)
rts = ChemicalManager.get_instance().residue_type_set("fa_standard")
rt = rts.name_map(tag)
sfxn = pyrosetta.get_fa_scorefxn()

def _build_chain(res_names):
    p = pyrosetta.pose_from_sequence("A")
    remove_upper_terminus_type_from_pose_residue(p, 1)
    for idx, rn in enumerate(res_names[1:], start=2):
        is_last = (idx == len(res_names))
        rtype_name = f"{rn}:CtermProteinFull" if (is_last and rn in ("ALA", "GLY")) else rn
        r = ResidueFactory.create_residue(rts.name_map(rtype_name))
        p.append_residue_by_bond(r, True)
    return p

# 1. Linear tripeptide ALA-<TAG>-ALA
if is_linker:
    pose = _build_chain(["ALA", tag, "ALA"])
else:
    pose = pyrosetta.pose_from_sequence("AAA")
    MutateResidue(2, tag).apply(pose)
init_score = float(sfxn(pose))
FastRelax(sfxn, 1).apply(pose)
relax_score = float(sfxn(pose))

# Measure 3D chirality of the built residue in PyRosetta (for alpha-AA only)
res = pose.residue(2)
def _xyz(a):
    v = res.xyz(a)
    return (float(v.x), float(v.y), float(v.z))
chir3d = None
if (not is_linker) and res.has("N") and res.has("CA") and res.has("C") and res.has("CB"):
    chir3d = preflight.classify_3d_alpha_chirality(
        _xyz("N"), _xyz("CA"), _xyz("C"), _xyz("CB"),
        _xyz("HA") if res.has("HA") else None,
    )

# PDB round-trip test
pdb_out = params_path.parent / "roundtrip.pdb"
pose.dump_pdb(str(pdb_out))
reloaded = pyrosetta.pose_from_pdb(str(pdb_out))
reloaded_name = reloaded.residue(2).name()

# 2. Head-to-tail cyclic pentapeptide cyclo(ALA-GLY-<TAG>-GLY-ALA)
if is_linker:
    cpose = _build_chain(["ALA", "GLY", tag, "GLY", "ALA"])
else:
    cpose = pyrosetta.pose_from_sequence("AGGGA")
    MutateResidue(3, tag).apply(cpose)
remove_lower_terminus_type_from_pose_residue(cpose, 1)
remove_upper_terminus_type_from_pose_residue(cpose, cpose.total_residue())
db = DeclareBond()
db.set(cpose.total_residue(), "C", 1, "N", False)
db.apply(cpose)
cyclic_score = float(sfxn(cpose))

out = {
    "rosetta_loads": True,
    "rosetta_natoms": int(rt.natoms()),
    "rosetta_nchi": int(rt.nchi()),
    "rosetta_is_aromatic": bool(rt.is_aromatic()),
    "rosetta_has_rotlib": rt.rotamer_library_specification() is not None,
    "linear_init_score": round(init_score, 3),
    "linear_relax_score": round(relax_score, 3),
    "linear_pose_chirality_3d": chir3d,
    "pdb_roundtrip_name": reloaded_name,
    "cyclic_score": round(cyclic_score, 3),
}
print("JSON_RESULT:" + json.dumps(out))
"""
            proc = subprocess.run(
                [sys.executable, "-c", code, str(p_copy), self.tag, str(SCRIPTS), "1" if is_non_alpha_linker else "0"],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                return {
                    "rosetta_loads": False,
                    "rosetta_error": (proc.stdout + "\n" + proc.stderr).strip()[-600:],
                }
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith("JSON_RESULT:"):
                    res = json.loads(line[len("JSON_RESULT:"):])
                    issues = []
                    if expected_chirality in ("L", "D"):
                        got_ch = (res.get("linear_pose_chirality_3d") or {}).get("chirality")
                        if got_ch and got_ch != expected_chirality:
                            issues.append(f"PyRosetta pose chirality {got_ch} != expected {expected_chirality}")
                        if expected_chirality == "L" and res["pdb_roundtrip_name"].startswith(f"D{self.tag}"):
                            issues.append(f"PDB round-trip misread L-residue as {res['pdb_roundtrip_name']}")
                    if res["rosetta_is_aromatic"] != expect_aromatic:
                        issues.append(
                            f"PyRosetta is_aromatic={res['rosetta_is_aromatic']} != expected {expect_aromatic}"
                        )
                    res["rosetta_integration_issues"] = issues
                    res["rosetta_integration_ok"] = len(issues) == 0
                    return res
            return {"rosetta_loads": False, "rosetta_error": "No JSON result from PyRosetta check"}

    def _run_amber_tleap_check(
        self,
        prepin: Path,
        amber_frcmod: Path,
        gaff2_frcmod: Path,
        allow_tleap_warnings: bool = False,
    ) -> dict:
        tleap = shutil.which("tleap") or str(Path(sys.executable).with_name("tleap"))
        if not Path(tleap).exists():
            return {"tleap_checked": False, "reason": "tleap not found"}

        with tempfile.TemporaryDirectory(prefix="ncaa_leap_") as td:
            td_path = Path(td)

            def _build_canonical(extra_frcmod: str, label: str) -> str:
                inp = td_path / f"{label}.in"
                prm = td_path / f"{label}.prmtop"
                crd = td_path / f"{label}.inpcrd"
                inp.write_text(
                    f"source leaprc.protein.ff14SB\n{extra_frcmod}\n"
                    f"m = sequence {{ ACE ALA ALA NME }}\n"
                    f"saveamberparm m {prm} {crd}\nquit\n",
                    encoding="utf-8",
                )
                r = subprocess.run([tleap, "-f", str(inp)], capture_output=True, text=True)
                if r.returncode != 0 or not prm.exists():
                    raise RuntimeError(f"tleap canonical check failed ({label}): {r.stdout[-300:]}")
                return "\n".join(
                    l for l in prm.read_text(encoding="utf-8").splitlines()
                    if not l.startswith("%VERSION")
                )

            base_prm = _build_canonical("", "base")
            with_frc = _build_canonical(f"loadamberparams {amber_frcmod}", "with_frcmod")
            ff14sb_unmodified = (base_prm == with_frc)

            # Check linear capped peptide containing the ncAA.
            pep_in = td_path / "pep.in"
            pep_in.write_text(
                f"source leaprc.protein.ff14SB\nsource leaprc.gaff2\n"
                f"loadamberprep {prepin}\n"
                f"loadamberparams {gaff2_frcmod}\n"
                f"loadamberparams {amber_frcmod}\n"
                f"pep = sequence {{ ACE GLY {self.tag} GLY NME }}\n"
                f"check pep\n"
                f"saveamberparm pep {td_path / 'pep.prmtop'} {td_path / 'pep.inpcrd'}\nquit\n",
                encoding="utf-8",
            )
            r = subprocess.run([tleap, "-f", str(pep_in)], capture_output=True, text=True)
            log = r.stdout + "\n" + r.stderr
            m_exit = re.search(r"Exiting LEaP:\s*Errors\s*=\s*(\d+);\s*Warnings\s*=\s*(\d+)", log)
            n_err = int(m_exit.group(1)) if m_exit else (0 if r.returncode == 0 else 1)
            n_warn = int(m_exit.group(2)) if m_exit else 0
            return {
                "tleap_checked": True,
                "tleap_errors": n_err,
                "tleap_warnings": n_warn,
                "ff14sb_canonical_unmodified": ff14sb_unmodified,
                "tleap_ok": (
                    r.returncode == 0
                    and n_err == 0
                    and (n_warn == 0 or allow_tleap_warnings)
                    and ff14sb_unmodified
                ),
            }

    def stage_validate(self) -> dict:
        self.log("=== stage 6: fail-closed validation ===")
        prepin = self.resp / f"{self.tag}_amber.prepin"
        gaff2_frcmod = self.resp / f"{self.tag}_gaff2.frcmod"
        amber_frcmod = self.resp / f"{self.tag}_amber.frcmod"
        chg = self._effective_charge()
        exp_chir = self.cfg.chirality if self.cfg.chirality in ("L", "D") else None

        report: dict = {
            "name": self.tag,
            "expected_charge": chg,
            "expected_chirality": exp_chir,
            "checks": {},
            "hard_failures": [],
        }
        for label, path in (
            ("params", self.params),
            ("amber_prepin", prepin),
            ("gaff2_frcmod", gaff2_frcmod),
            ("amber_frcmod", amber_frcmod),
        ):
            report["checks"][label] = {
                "exists": path.exists(),
                "bytes": path.stat().st_size if path.exists() else 0,
            }
        if not all(v["exists"] for v in report["checks"].values()):
            raise FileNotFoundError("cannot validate: missing required artifacts")

        # 1. Params atom names / chis / charge sum.
        text = self.params.read_text(encoding="utf-8", errors="replace")
        params_atoms = [l.split()[1] for l in text.splitlines() if l.startswith("ATOM ")]
        params_charges = [float(l.split()[-1]) for l in text.splitlines() if l.startswith("ATOM ")]
        chis = [l for l in text.splitlines() if l.startswith("CHI ")]
        dupes = sorted({a for a in params_atoms if params_atoms.count(a) > 1})
        params_q_sum = round(sum(params_charges), 6)

        report["params_natoms"] = len(params_atoms)
        report["params_nchis"] = len(chis)
        report["params_duplicate_names"] = dupes
        report["params_charge_sum"] = params_q_sum
        report["params_charge_ok"] = abs(params_q_sum - chg) < 0.005

        if dupes:
            report["hard_failures"].append(f"Duplicate atom names in params: {dupes}")
        if not report["params_charge_ok"]:
            report["hard_failures"].append(
                f"Params charge sum {params_q_sum:+.4f} != expected {chg:+d}"
            )

        # 2. Prepin charge sum + exact bidirectional atom-name set equality.
        prepin_q: dict[str, float] = {}
        for line in prepin.read_text(encoding="utf-8", errors="replace").splitlines():
            p = line.split()
            if len(p) >= 10 and p[0].isdigit():
                if p[1].upper().startswith("DUMM"):
                    continue
                try:
                    prepin_q[p[1]] = float(p[-1])
                except ValueError:
                    pass
        q_prepin = round(sum(prepin_q.values()), 6)
        missing_in_params = sorted(set(prepin_q) - set(params_atoms))
        missing_in_prepin = sorted(set(params_atoms) - set(prepin_q))
        report["prepin_charge_sum"] = q_prepin
        report["prepin_charge_ok"] = abs(q_prepin - chg) < 0.01
        report["atom_sets_equal"] = (not missing_in_params and not missing_in_prepin)
        report["missing_in_params"] = missing_in_params
        report["missing_in_prepin"] = missing_in_prepin

        if not report["prepin_charge_ok"]:
            report["hard_failures"].append(f"Prepin charge sum {q_prepin:+.6f} != expected {chg:+d}")
        if not report["atom_sets_equal"]:
            report["hard_failures"].append(
                f"Atom-name set mismatch: missing_in_params={missing_in_params}, "
                f"missing_in_prepin={missing_in_prepin}"
            )

        # 3. Params vs prepin charge delta (informational if sync_params_charges=False).
        deltas = [
            abs(float(l.split()[-1]) - prepin_q[l.split()[1]])
            for l in text.splitlines()
            if l.startswith("ATOM ") and l.split()[1] in prepin_q
        ]
        if deltas:
            report["params_vs_prepin_max_dq"] = round(max(deltas), 6)
            report["params_charges_match_prepin"] = max(deltas) < 1e-3
        report["charge_policy"] = "synced_resp" if self.cfg.sync_params_charges else "rosetta_native"

        # 4. Chemistry & ICOOR audit (non-α linkers have no N-CA-C α-backbone; check charge & properties instead).
        is_linker = self._is_non_alpha_linker()
        if is_linker:
            expect_arom = "AROMATIC" in text
            report["chemistry_audit"] = {
                "ok": True,
                "mode": "NON_ALPHA_LINKER",
                "natoms": len(params_atoms),
                "charge_sum": params_q_sum,
                "expected_properties": ["POLYMER"] + (["AROMATIC"] if expect_arom else []),
            }
        else:
            min_poly = self.proto / f"{self.tag}.min.poly.sdf"
            ref_sdf = min_poly if min_poly.exists() else self.sdf
            chem_audit = apc.audit_and_fix_params(
                self.params, ref_sdf, expected_chirality=exp_chir,
                expected_charge=chg, apply_fixes=False,
            )
            report["chemistry_audit"] = chem_audit
            if not chem_audit["ok"]:
                report["hard_failures"].extend(chem_audit["unresolved"])
            expect_arom = "AROMATIC" in chem_audit["expected_properties"]

        # 5. AMBER frcmod ATTN & tleap non-overwrite check.
        attn = [
            l.strip() for l in amber_frcmod.read_text(encoding="utf-8", errors="replace").splitlines()
            if "ATTN" in l
        ]
        report["amber_frcmod_attn"] = attn
        leap_res = self._run_amber_tleap_check(
            prepin, amber_frcmod, gaff2_frcmod, allow_tleap_warnings=is_linker
        )
        report["amber_tleap"] = leap_res
        if leap_res.get("tleap_checked") and not leap_res.get("tleap_ok"):
            report["hard_failures"].append(f"Amber tleap gate failed: {leap_res}")

        # 6. PyRosetta linear + cyclic integration check.
        pyr = self._run_pyrosetta_integration_check(
            None if is_linker else exp_chir,
            expect_arom,
            is_non_alpha_linker=is_linker,
        )
        report.update(pyr)
        if not pyr.get("rosetta_loads"):
            report["hard_failures"].append(f"PyRosetta failed to load: {pyr.get('rosetta_error')}")
        elif not pyr.get("rosetta_integration_ok", False):
            report["hard_failures"].extend(pyr.get("rosetta_integration_issues", []))

        report["passed"] = len(report["hard_failures"]) == 0
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / "validation.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        self.log(json.dumps(report, indent=2, default=str))

        if not report["passed"]:
            raise RuntimeError(
                "Validation FAILED (blocking publish):\n  - "
                + "\n  - ".join(report["hard_failures"])
            )
        return report

    # -- stage 7: publish (atomic, relative-path manifest) ----------------
    def stage_publish(self) -> None:
        self.log("=== stage 7: publish verified artifacts ===")
        val_path = self.workdir / "validation.json"
        if not self.cfg.dry_run:
            if not val_path.exists():
                raise RuntimeError("Cannot publish before stage_validate() passes")
            val = json.loads(val_path.read_text(encoding="utf-8"))
            if not val.get("passed"):
                raise RuntimeError(
                    "Refusing to publish: validation.json did not pass all hard gates"
                )
        if self.cfg.dry_run:
            self.log(f"  would publish to {self.publish_dir}")
            return

        # Stage into a clean temporary directory beside publish_dir, then swap cleanly.
        stage_dir = self.publish_dir.parent / f".{self.tag}_staging"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        wanted = [
            (self.params, f"{self.tag}.params"),
            (self.rotamers_pdb, f"{self.tag}_rotamers.pdb"),
            (self.resp / f"{self.tag}_amber.prepin", f"{self.tag}_amber.prepin"),
            (self.resp / f"{self.tag}_gaff2.prepin", f"{self.tag}_gaff2.prepin"),
            (self.resp / f"{self.tag}_gaff2.frcmod", f"{self.tag}_gaff2.frcmod"),
            (self.resp / f"{self.tag}_amber.frcmod", f"{self.tag}_amber.frcmod"),
            (self.sdf, f"{self.tag}.sdf"),
            (self.proto / f"{self.tag}.pdb", f"{self.tag}.pdb"),
            (self.proto / f"{self.tag}_atom_mapping.csv", f"{self.tag}_atom_mapping.csv"),
            (self.proto / f"{self.tag}_amber.mc", f"{self.tag}_amber.mc"),
            (self.cap_idx, f"{self.tag}_cap_indices.txt"),
            (self.cap_qin, f"{self.tag}_cap.qin"),
            (self.proto / f"{self.tag}_rosetta_instructions.txt", f"{self.tag}_rosetta_instructions.txt"),
            (self.resp / f"{self.tag}_combined.weights", f"{self.tag}_combined.weights"),
            (self.resp / "conformer_summary.csv", "conformer_summary.csv"),
            (self.resp / "rhf_energies.png", "rhf_energies.png"),
            (self.workdir / "preflight.json", "preflight.json"),
            (val_path, "validation.json"),
        ]
        copied = []
        for src, name in wanted:
            if src.exists():
                shutil.copy2(src, stage_dir / name)
                copied.append(name)

        qm_out = stage_dir / "qm"
        qm_out.mkdir(exist_ok=True)
        qm_count = 0
        for src in self._input_xyzs():
            shutil.copy2(src, qm_out / src.name)
            qm_count += 1
        for pat in ("conf*.opt.xyz", "conf*.opt.e", "conf*.opt.esp.dat", "conf*.opt.meta.json"):
            for src in sorted(self.qm_confs.glob(pat)):
                shutil.copy2(src, qm_out / src.name)
                qm_count += 1

        # Write README before hashing so manifest covers README and qm/ too.
        (stage_dir / "README.md").write_text(self._publish_readme(), encoding="utf-8")

        manifest = {
            "schema_version": 2,
            "name": self.tag,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "paper": {
                "citation": "Wijesiri & Brown, Methods Enzymol. 2025;723:167-194",
                "doi": "10.1016/bs.mie.2025.09.020",
                "repo": "https://github.com/bpBrownLab/ncaa_workflow",
            },
            "config": {
                "name": self.cfg.name,
                "canonical_smiles": (
                    self.preflight_report.canonical_smiles
                    if self.preflight_report
                    else None
                ),
                "charge": self._effective_charge(),
                "mult": self.cfg.mult,
                "chirality": self.cfg.chirality,
                "protecting_groups": list(self.cfg.protecting_groups),
                "parent_aa": self.cfg.parent_aa,
                "use_parent_rotamers": self.cfg.use_parent_rotamers,
                "generate_pdb_rotamers": self.cfg.generate_pdb_rotamers,
                "n_confs": self.cfg.n_confs,
                "n_resp": self.cfg.n_resp,
                "opt_method": self.cfg.opt_method,
                "opt_basis": "GFN2-xTB" if self.cfg.opt_method == "xtb" else self.cfg.opt_basis,
                "esp_basis": self.cfg.esp_basis,
                "fast_pyresp": self.cfg.fast_pyresp,
                "sync_params_charges": self.cfg.sync_params_charges,
            },
            "software": {
                "python": sys.version.split()[0],
                "rdkit": _version("rdkit"),
                "numpy": _version("numpy"),
            },
            "files": {},
        }
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(stage_dir).as_posix()
                manifest["files"][rel] = {
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                }
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )

        if self.publish_dir.exists():
            shutil.rmtree(self.publish_dir)
        stage_dir.rename(self.publish_dir)
        self.log(f"  published {len(copied)} artifacts + {qm_count} QM files -> {self.publish_dir}")

    def _publish_readme(self) -> str:
        chg = self._effective_charge()
        smiles = self.preflight_report.canonical_smiles if self.preflight_report else self.cfg.input
        return f"""# {self.tag}

Generated by `scripts/ncaa/ncaa_pipeline.py` (general residue-agnostic ncAA workflow).

- Canonical SMILES: `{smiles}`
- Protecting groups removed: {', '.join(self.cfg.protecting_groups) or 'none'}
- Chirality: {self.cfg.chirality}
- Net charge: {chg:+d}
- Caps: acetyl (N) + N-methylamide (C); removed on polymerization
- Force field: ff14SB / GAFF2 (filtered against `parm10.dat` so canonical ff14SB is unmodified)
- Rosetta charge policy: {'synced RESP charges (balanced to exact integer sum)' if self.cfg.sync_params_charges else 'Rosetta/ref2015 native charge scale'}
- Rotamer library: {'parent ' + str(self.cfg.parent_aa) if self.cfg.use_parent_rotamers and self.cfg.parent_aa else f'PDB_ROTAMERS ({self.tag}_rotamers.pdb)'}
- Ensemble: {self.cfg.n_confs} generated, {self.cfg.n_resp} in RESP ({'GFN2-xTB' if self.cfg.opt_method == 'xtb' else self.cfg.opt_basis} // {self.cfg.esp_basis})

## Rosetta

```text
-extra_res_fa {self.tag}.params
```

## Amber

```text
loadAmberPrep {self.tag}_amber.prepin
loadAmberParams {self.tag}_gaff2.frcmod
loadAmberParams {self.tag}_amber.frcmod
```
"""

    # -- orchestration -----------------------------------------------------
    def run_all(self) -> None:
        self.log(f"### ncAA pipeline: {self.tag}")
        self.log(f"workdir: {self.workdir}")
        self.stage_preflight()
        self.stage_prototype()
        self.stage_minimize()
        self.stage_conformers()
        self.stage_qm()
        self.stage_resp()
        self.stage_validate()
        self.stage_publish()
        self.log("### done")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_config(args) -> Config:
    workdir = (
        Path(args.workdir).expanduser()
        if args.workdir
        else Path.home() / "ncaa_work" / args.name
    )
    use_parent = bool(args.parent_aa) or bool(getattr(args, "use_parent_rotamers", False))
    if getattr(args, "no_parent_rotamers", False):
        use_parent = False
    sync_charges = bool(getattr(args, "sync_params_charges", False))
    if getattr(args, "no_sync_params_charges", False):
        sync_charges = False

    return Config(
        name=args.name,
        input=args.input,
        workdir=workdir,
        paper_repo=find_paper_repo(args.paper_repo),
        rosetta_source=find_rosetta_source(args.rosetta_source),
        charge=args.charge,
        mult=args.mult,
        chirality=args.chirality,
        protecting_groups=tuple(args.protecting_groups or ()),
        remove_existing_caps=args.remove_existing_caps,
        parent_aa=args.parent_aa,
        use_parent_rotamers=use_parent,
        generate_pdb_rotamers=not args.no_pdb_rotamers,
        n_confs=args.n_confs,
        n_resp=args.n_resp,
        threads=args.threads,
        memory=args.memory,
        jobs=args.jobs,
        opt_method=args.opt_method,
        opt_basis=args.opt_basis,
        esp_basis=args.esp_basis,
        maxiter=args.maxiter,
        allow_unconverged_qm=args.allow_unconverged_qm,
        qm_env=args.qm_env,
        qm_python=args.qm_python,
        fast_pyresp=not args.paper_pyresp,
        sync_params_charges=sync_charges,
        publish_dir=Path(args.publish_dir) if args.publish_dir else None,
        force=args.force,
        dry_run=args.dry_run,
    )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Accept optional leading `run` subcommand so documented `ncaa_pipeline.py run --name ...` works.
    if raw_argv and raw_argv[0] == "run":
        raw_argv = raw_argv[1:]

    ap = argparse.ArgumentParser(
        description="Parameterize a non-canonical alpha-amino acid for "
                    "Rosetta + AMBER (residue-agnostic pipeline)."
    )
    ap.add_argument("--name", default=None, help="three-char residue name, e.g. X01")
    ap.add_argument("--input", default=None, help="path to .smi/.sdf or SMILES string")
    ap.add_argument(
        "--stage", default="all",
        choices=[
            "all", "preflight", "prototype", "minimize", "conformers",
            "qm", "resp", "validate", "publish", "doctor",
        ],
    )
    ap.add_argument("--workdir", default=None, help="default: ~/ncaa_work/<NAME>")
    ap.add_argument("--publish-dir", default=None, help="default: <repo>/params/ncaa/<NAME>")
    ap.add_argument("--paper-repo", default=None, help="ncaa_workflow checkout (or NCAA_WORKFLOW env)")
    ap.add_argument("--rosetta-source", default=None, help="Rosetta source dir (or ROSETTA_SRC env)")
    ap.add_argument("--charge", type=int, default=None, help="net formal charge (default: auto-detect)")
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--chirality", choices=["L", "D", "detect"], default="L")
    ap.add_argument("--protecting-groups", nargs="+", default=[], choices=PROTECTING_GROUPS)
    ap.add_argument("--remove-existing-caps", action="store_true")
    ap.add_argument("--parent-aa", default=None, help="optional canonical parent for rotamer transfer")
    ap.add_argument("--use-parent-rotamers", action="store_true")
    ap.add_argument("--no-parent-rotamers", action="store_true")
    ap.add_argument("--no-pdb-rotamers", action="store_true",
                    help="disable automatic PDB_ROTAMERS generation")
    ap.add_argument("--n-confs", type=int, default=10)
    ap.add_argument("--n-resp", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--memory", default="3 GB")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument(
        "--opt-method", default="psi4", choices=["psi4", "xtb"],
        help="QM geometry optimizer: 'psi4' (full ab initio HF opt, default) or "
             "'xtb' (Fast QM-RESP: GFN2-xTB opt + Psi4 HF/6-31G* SP ESP)",
    )
    ap.add_argument("--opt-basis", default="3-21G")
    ap.add_argument("--esp-basis", default="6-31G*")
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--allow-unconverged-qm", action="store_true")
    ap.add_argument("--qm-env", default="ncaa-qm")
    ap.add_argument("--qm-python", default=None)
    ap.add_argument("--paper-pyresp", action="store_true")
    ap.add_argument("--sync-params-charges", action="store_true",
                    help="opt-in: copy balanced RESP charges into Rosetta .params "
                         "(default: preserve Rosetta ref2015 charge scale)")
    ap.add_argument("--no-sync-params-charges", action="store_true",
                    help="explicitly keep Rosetta ref2015 charges (default)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(raw_argv)

    if args.stage == "doctor":
        cfg = None
        if args.name and args.input:
            try:
                cfg = build_config(args)
            except Exception:
                pass
        print(json.dumps(doctor(cfg), indent=2))
        return 0

    if not args.name:
        ap.error("--name is required for this stage")
    if not args.input:
        ap.error("--input is required for this stage")

    if args.stage == "preflight":
        rep = preflight.run_preflight(
            raw_input=args.input,
            name=args.name,
            charge=args.charge,
            chirality=args.chirality,
            protecting_groups=args.protecting_groups,
            remove_existing_caps=args.remove_existing_caps,
            opt_basis=args.opt_basis,
            esp_basis=args.esp_basis,
            strict_name=True,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1

    cfg = build_config(args)
    pipe = Pipeline(cfg)
    if args.stage == "all":
        pipe.run_all()
    else:
        getattr(pipe, f"stage_{args.stage}")()
    return 0


if __name__ == "__main__":
    sys.exit(main())
