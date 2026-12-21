#!/usr/bin/env python3
"""
Token-authenticated Compute Worker for Split Streamlit Cloud <-> Local/Ubuntu Execution.

Run this on your Mac or Ubuntu workstation (inside the `rosetta` conda environment)
and expose it via Cloudflare Tunnel (`cloudflared tunnel --url http://127.0.0.1:8765`),
Tailscale Funnel, or SSH/ngrok. Then paste the URL + Bearer token into the
Streamlit app's sidebar (`Remote Compute Backend`).

Zero extra dependencies: uses only Python's standard library (`http.server`,
`threading`, `subprocess`) plus the repo's existing `ncaa_pipeline.py` and
`run_peptide_bench.py`.

Security invariants:
  - Constant-time Bearer token auth on all endpoints except `/health`
  - Strict allowlists for residue tags, stages, protecting groups, and basis sets
  - No raw shell commands or client-supplied filesystem paths (jobs are sandboxed
    under `--jobs-root/<job_id>`)
  - `publish` into the git repo is disabled by default unless `--allow-publish` is passed
  - List-based `subprocess.Popen` (never `shell=True`) and bounded concurrency
"""

from __future__ import annotations

import argparse
import base64
import hmac
import importlib.util
import io
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_params_chemistry as apc  # noqa: E402
import ncaa_pipeline as ncaa  # noqa: E402

ALLOWED_STAGES = [
    "preflight", "prototype", "minimize", "conformers",
    "qm", "resp", "validate", "publish",
]
ALLOWED_PGS = set(ncaa.PROTECTING_GROUPS)
TAG_RE = re.compile(r"^[A-Z0-9]{3}$")
BASIS_RE = re.compile(r"^[A-Za-z0-9*+()\-_/]+$")
MEMORY_RE = re.compile(r"^\d+(\.\d+)?\s*(MB|GB)$", re.IGNORECASE)
MAX_BODY_BYTES = 12 * 1024 * 1024  # 12 MB


def detect_worker_capabilities(qm_env: str = "ncaa-qm", allow_publish: bool = False) -> dict[str, Any]:
    """Inspect local compute capabilities of this worker interpreter + conda stack."""
    py_path = Path(sys.executable)
    bin_dir = py_path.parent

    rdkit_ver = None
    try:
        import rdkit  # noqa: F401
        rdkit_ver = getattr(rdkit, "__version__", "installed")
    except Exception:
        pass

    pyrosetta_ok = importlib.util.find_spec("pyrosetta") is not None
    openmm_ok = importlib.util.find_spec("openmm") is not None

    amber_bins = {}
    for tool in ("antechamber", "parmchk2", "prepgen", "tleap", "py_resp.py"):
        sibling = bin_dir / tool
        amber_bins[tool] = str(sibling) if sibling.is_file() else shutil.which(tool)
    amber_all = all(amber_bins.values())

    paper_repo = None
    rosetta_src = None
    try:
        pr = ncaa.find_paper_repo(None)
        if pr and pr.is_dir():
            paper_repo = str(pr)
    except Exception:
        pass
    try:
        rs = ncaa.find_rosetta_source(None)
        if rs and rs.is_dir():
            rosetta_src = str(rs)
    except Exception:
        pass

    # Locate Psi4 interpreter
    qm_python = None
    qm_cands: list[Path] = []
    if os.environ.get("NCAA_QM_PYTHON"):
        qm_cands.append(Path(os.environ["NCAA_QM_PYTHON"]).expanduser())
    if py_path.parent.name == "bin" and py_path.parent.parent.parent.name == "envs":
        qm_cands.append(py_path.parent.parent.parent / qm_env / "bin" / "python")
    for base in (
        Path("/opt/homebrew/Caskroom/miniforge/base"),
        Path("/opt/homebrew/Caskroom/miniconda/base"),
        Path.home() / "miniforge3",
        Path.home() / "miniconda3",
        Path.home() / "anaconda3",
        Path("/opt/conda"),
    ):
        qm_cands.append(base / "envs" / qm_env / "bin" / "python")

    psi4_ok = False
    for cand in qm_cands:
        if cand.is_file():
            try:
                r = subprocess.run(
                    [str(cand), "-c", "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('psi4') else 1)"],
                    capture_output=True,
                    timeout=5,
                )
                if r.returncode == 0:
                    qm_python = str(cand)
                    psi4_ok = True
                    break
            except Exception:
                pass
    if not psi4_ok and importlib.util.find_spec("psi4") is not None:
        qm_python = str(py_path)
        psi4_ok = True

    pub_base = REPO_ROOT / "params" / "ncaa"
    published_tags = (
        sorted(d.name for d in pub_base.iterdir() if d.is_dir() and (d / "manifest.json").exists())
        if pub_base.is_dir() else []
    )

    can_rdkit = rdkit_ver is not None
    can_prototype = bool(can_rdkit and paper_repo and rosetta_src)
    can_qm = bool(psi4_ok)
    can_resp = bool(amber_all and paper_repo)
    can_pyrosetta = bool(pyrosetta_ok)
    can_amber_md = bool(amber_bins["tleap"] and openmm_ok)
    full_local = can_prototype and can_qm and can_resp and can_pyrosetta

    return {
        "worker_version": 1,
        "python": str(py_path),
        "rdkit_version": rdkit_ver,
        "pyrosetta": can_pyrosetta,
        "openmm": openmm_ok,
        "amber_all": amber_all,
        "tleap": bool(amber_bins["tleap"]),
        "psi4": can_qm,
        "qm_env": qm_env,
        "paper_repo_ok": bool(paper_repo),
        "rosetta_source_ok": bool(rosetta_src),
        "can_rdkit": can_rdkit,
        "can_prototype": can_prototype,
        "can_qm": can_qm,
        "can_resp": can_resp,
        "can_pyrosetta": can_pyrosetta,
        "can_amber_md": can_amber_md,
        "full_local": full_local,
        "allow_publish": allow_publish,
        "published_tags": published_tags,
    }


def _safe_read_text(path: Path, max_chars: int = 400_000) -> str | None:
    if not path.is_file():
        return None
    txt = path.read_text(encoding="utf-8", errors="replace")
    return txt[:max_chars]


def _zip_dir_bytes(directory: Path, max_bytes: int = 45_000_000) -> bytes:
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


class JobManager:
    """Thread-safe manager for async PyRosetta / Psi4 / AmberTools jobs."""

    def __init__(
        self,
        jobs_root: Path,
        qm_env: str = "ncaa-qm",
        max_concurrent: int = 2,
        allow_publish: bool = False,
    ) -> None:
        self.jobs_root = jobs_root.resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.qm_env = qm_env
        self.allow_publish = allow_publish
        self.sem = threading.Semaphore(max(1, max_concurrent))
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.procs: dict[str, subprocess.Popen | None] = {}

    def active_count(self) -> int:
        with self.lock:
            return sum(1 for j in self.jobs.values() if j["status"] in ("queued", "running"))

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            items = []
            for j in self.jobs.values():
                res = j.get("result") or {}
                item = {
                    "job_id": j["job_id"],
                    "kind": j["kind"],
                    "tag": j["tag"],
                    "status": j["status"],
                    "current_stage": j.get("current_stage"),
                    "created_at": j["created_at"],
                    "elapsed_s": round(
                        (j["finished_at"] or time.time()) - j["started_at"]
                        if j["started_at"] else 0.0,
                        1,
                    ),
                    "error": j.get("error"),
                }
                if j["kind"] == "pipeline":
                    item["has_params"] = bool(res.get("has_params"))
                    item["has_resp_amber"] = bool(res.get("has_prepin") and res.get("has_amber_frcmod"))
                    val_obj = res.get("validation") or {}
                    item["validation_passed"] = bool(val_obj.get("passed")) if val_obj else False
                    pf_obj = res.get("preflight") or {}
                    item["canonical_smiles"] = pf_obj.get("canonical_smiles") or (j.get("req") or {}).get("smiles") or ""
                items.append(item)
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return items[:50]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            j = self.jobs.get(job_id)
            if j is None:
                return None
            out = {
                "job_id": j["job_id"],
                "kind": j["kind"],
                "tag": j["tag"],
                "status": j["status"],
                "current_stage": j.get("current_stage"),
                "stage_statuses": dict(j.get("stage_statuses", {})),
                "created_at": j["created_at"],
                "elapsed_s": round(
                    (j["finished_at"] or time.time()) - j["started_at"]
                    if j["started_at"] else 0.0,
                    1,
                ),
                "log_tail": "\n".join(j["logs"][-120:]),
                "log_lines": len(j["logs"]),
                "error": j.get("error"),
                "result": j.get("result"),
            }
            return out

    def get_job_dir(self, job_id: str) -> Path | None:
        with self.lock:
            j = self.jobs.get(job_id)
            return Path(j["workdir"]) if j else None

    def cancel_job(self, job_id: str) -> bool:
        with self.lock:
            j = self.jobs.get(job_id)
            if not j or j["status"] not in ("queued", "running"):
                return False
            j["cancelled"] = True
            proc = self.procs.get(job_id)
        self._append_log(job_id, "[worker] cancellation requested — terminating process group...")
        if proc is not None and proc.poll() is None:
            def _terminate_tree(p: subprocess.Popen) -> None:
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

            threading.Thread(target=_terminate_tree, args=(proc,), daemon=True).start()
        return True

    def _append_log(self, job_id: str, line: str) -> None:
        with self.lock:
            j = self.jobs.get(job_id)
            if j is not None:
                j["logs"].append(line)
                if len(j["logs"]) > 4000:
                    j["logs"] = j["logs"][-2500:]

    def _run_cmd(self, job_id: str, cmd: list[str], cwd: Path) -> int:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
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
        with self.lock:
            self.procs[job_id] = proc
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                self._append_log(job_id, raw.rstrip("\n"))
        finally:
            proc.stdout.close()
        rc = proc.wait()
        with self.lock:
            self.procs[job_id] = None
        return rc

    # -- Pipeline job submission -----------------------------------------
    def submit_pipeline(self, req: dict[str, Any]) -> dict[str, Any]:
        tag = str(req.get("name", "")).strip().upper()
        if not TAG_RE.match(tag):
            raise ValueError(f"Invalid 3-char residue name '{tag}' (must match ^[A-Z0-9]{{3}}$).")

        stages = [str(s).strip() for s in req.get("stages", [])]
        if not stages:
            raise ValueError("At least one pipeline stage must be selected.")
        for st in stages:
            if st not in ALLOWED_STAGES:
                raise ValueError(f"Unknown stage '{st}'.")
            if st == "publish" and not self.allow_publish:
                raise ValueError("Remote 'publish' stage is disabled on this worker (start with --allow-publish to enable).")

        pgs = [str(g).strip() for g in req.get("protecting_groups", [])]
        for g in pgs:
            if g not in ALLOWED_PGS:
                raise ValueError(f"Unsupported protecting group '{g}'.")

        chirality = str(req.get("chirality", "L")).strip()
        if chirality not in ("L", "D", "detect"):
            raise ValueError(f"Invalid chirality '{chirality}'.")

        opt_method = str(req.get("opt_method", "psi4")).strip().lower()
        if opt_method not in ("psi4", "xtb"):
            raise ValueError(f"Invalid opt_method '{opt_method}' (expected 'psi4' or 'xtb').")

        opt_basis = str(req.get("opt_basis", "3-21G")).strip()
        esp_basis = str(req.get("esp_basis", "6-31G*")).strip()
        if not BASIS_RE.match(opt_basis) or not BASIS_RE.match(esp_basis):
            raise ValueError("Invalid basis set syntax.")

        memory = str(req.get("memory", "3 GB")).strip()
        if not MEMORY_RE.match(memory):
            raise ValueError(f"Invalid memory string '{memory}' (use e.g. '3 GB').")

        parent_aa = req.get("parent_aa")
        if parent_aa:
            parent_aa = str(parent_aa).strip().upper()
            if not TAG_RE.match(parent_aa):
                raise ValueError(f"Invalid parent_aa '{parent_aa}'.")
        else:
            parent_aa = None

        job_id = f"pipe_{tag}_{uuid.uuid4().hex[:8]}"
        workdir = self.jobs_root / job_id
        workdir.mkdir(parents=True, exist_ok=True)

        # Resolve input (either SMILES or base64-uploaded .smi/.sdf file)
        input_arg: str
        if req.get("input_b64") and req.get("input_filename"):
            safe_fn = Path(str(req["input_filename"])).name
            if not safe_fn.lower().endswith((".smi", ".smiles", ".sdf")):
                raise ValueError("Uploaded input file must be .smi, .smiles, or .sdf.")
            raw_bytes = base64.b64decode(req["input_b64"])
            in_path = workdir / f"input_{safe_fn}"
            in_path.write_bytes(raw_bytes)
            input_arg = str(in_path)
        else:
            smi = str(req.get("smiles", "")).strip()
            if not smi or len(smi) > 2000:
                raise ValueError("SMILES string is required and must be <= 2000 characters.")
            input_arg = smi

        charge = req.get("charge")
        if charge is not None:
            charge = int(charge)
            if not (-6 <= charge <= 6):
                raise ValueError("Charge out of allowed range (-6..+6).")

        n_confs = max(1, min(50, int(req.get("n_confs", 10))))
        n_resp = max(1, min(20, int(req.get("n_resp", 5))))
        threads = max(1, min(16, int(req.get("threads", 2))))
        jobs_par = max(1, min(8, int(req.get("jobs", 2))))
        maxiter = max(50, min(500, int(req.get("maxiter", 200))))

        base_args = [
            sys.executable,
            str(SCRIPT_DIR / "ncaa_pipeline.py"),
            "--name", tag,
            "--input", input_arg,
            "--workdir", str(workdir),
            "--chirality", chirality,
            "--n-confs", str(n_confs),
            "--n-resp", str(n_resp),
            "--threads", str(threads),
            "--jobs", str(jobs_par),
            "--memory", memory,
            "--opt-method", opt_method,
            "--opt-basis", opt_basis,
            "--esp-basis", esp_basis,
            "--maxiter", str(maxiter),
            "--qm-env", self.qm_env,
        ]
        if charge is not None:
            base_args += ["--charge", str(charge)]
        if pgs:
            base_args += ["--protecting-groups", *pgs]
        if req.get("remove_existing_caps"):
            base_args.append("--remove-existing-caps")
        if parent_aa:
            base_args += ["--parent-aa", parent_aa]
            base_args.append("--use-parent-rotamers" if req.get("use_parent_rotamers") else "--no-parent-rotamers")
        else:
            base_args.append("--no-parent-rotamers")
        if not req.get("generate_pdb_rotamers", True):
            base_args.append("--no-pdb-rotamers")
        if req.get("sync_params_charges"):
            base_args.append("--sync-params-charges")
        if req.get("force"):
            base_args.append("--force")

        rec = {
            "job_id": job_id,
            "kind": "pipeline",
            "tag": tag,
            "workdir": str(workdir),
            "status": "queued",
            "current_stage": None,
            "stage_statuses": {s: "pending" for s in stages},
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "logs": [f"[worker] queued pipeline job {job_id} ({tag}) stages={stages}"],
            "error": None,
            "cancelled": False,
            "result": None,
        }
        with self.lock:
            self.jobs[job_id] = rec

        t = threading.Thread(
            target=self._exec_pipeline_job,
            args=(job_id, tag, workdir, stages, base_args),
            daemon=True,
        )
        t.start()
        return {"job_id": job_id, "status": "queued", "tag": tag}

    def _collect_pipeline_result(self, workdir: Path, tag: str) -> dict[str, Any]:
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

        chem_audit = None
        if params_p.exists() and sdf_p.exists():
            try:
                chem_audit = apc.audit_and_fix_params(params_p, sdf_p, apply_fixes=False)
            except Exception as exc:
                chem_audit = {"ok": False, "error": str(exc)}

        qm_xyz = {}
        if qm.is_dir():
            for xyz in sorted(qm.glob("*.opt.xyz"))[:20]:
                qm_xyz[xyz.name] = _safe_read_text(xyz, max_chars=80_000)

        val_obj = None
        if val_p.exists():
            try:
                val_obj = json.loads(val_p.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {
            "tag": tag,
            "has_params": params_p.exists(),
            "has_rotamers": rot_p.exists(),
            "has_prepin": prepin_p.exists(),
            "has_amber_frcmod": amber_frc_p.exists(),
            "params_text": _safe_read_text(params_p),
            "rotamers_pdb_text": _safe_read_text(rot_p),
            "min_sdf_text": _safe_read_text(sdf_p),
            "prepin_text": _safe_read_text(prepin_p),
            "amber_frcmod_text": _safe_read_text(amber_frc_p),
            "gaff2_frcmod_text": _safe_read_text(gaff_frc_p),
            "conformer_summary_csv": _safe_read_text(conf_csv),
            "validation": val_obj,
            "chemistry_audit": chem_audit,
            "qm_xyz_files": qm_xyz,
            "pipeline_log_tail": (_safe_read_text(workdir / "pipeline.log") or "")[-12000:],
        }

    def _exec_pipeline_job(
        self,
        job_id: str,
        tag: str,
        workdir: Path,
        stages: list[str],
        base_args: list[str],
    ) -> None:
        with self.sem:
            with self.lock:
                j = self.jobs[job_id]
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["finished_at"] = time.time()
                    return
                j["status"] = "running"
                j["started_at"] = time.time()

            failed_msg = None
            for st in stages:
                with self.lock:
                    if self.jobs[job_id]["cancelled"]:
                        failed_msg = "Cancelled by user"
                        break
                    self.jobs[job_id]["current_stage"] = st
                    self.jobs[job_id]["stage_statuses"][st] = "running"

                self._append_log(job_id, f"=== [worker] starting stage: {st} ===")
                rc = self._run_cmd(job_id, [*base_args, "--stage", st], REPO_ROOT)
                with self.lock:
                    self.jobs[job_id]["stage_statuses"][st] = "done" if rc == 0 else "failed"
                if rc != 0:
                    failed_msg = f"Stage '{st}' failed with exit code {rc}"
                    break

            result = self._collect_pipeline_result(workdir, tag)
            with self.lock:
                j = self.jobs[job_id]
                j["current_stage"] = None
                j["finished_at"] = time.time()
                j["result"] = result
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["error"] = "Cancelled by user"
                elif failed_msg:
                    j["status"] = "failed"
                    j["error"] = failed_msg
                else:
                    j["status"] = "completed"

    def _resolve_extra_ncaa_sources(
        self,
        extra_sources: list[dict[str, Any]] | None,
        in_dir: Path,
        primary_tag: str | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve additional ncAA parameter sets (multi-ncAA peptides) to local paths."""
        resolved: list[dict[str, Any]] = []
        seen_tags: set[str] = {primary_tag.upper()} if primary_tag else set()
        for item in extra_sources or []:
            if not isinstance(item, dict):
                continue
            etag = str(item.get("tag") or item.get("published_tag") or "").strip().upper()
            if not TAG_RE.match(etag) or etag in seen_tags:
                continue
            seen_tags.add(etag)
            entry: dict[str, Any] = {
                "tag": etag,
                "params": None,
                "rotamers": None,
                "prepin": None,
                "frcmod": None,
                "gaff2_frcmod": None,
            }
            src_jid = item.get("params_source_job_id") or item.get("source_job_id")
            ptag = item.get("published_tag")
            if src_jid:
                sdir = self.get_job_dir(str(src_jid))
                if sdir:
                    if (sdir / "prototype" / f"{etag}.params").is_file():
                        entry["params"] = sdir / "prototype" / f"{etag}.params"
                    if (sdir / "prototype" / f"{etag}_rotamers.pdb").is_file():
                        entry["rotamers"] = sdir / "prototype" / f"{etag}_rotamers.pdb"
                    if (sdir / "resp" / f"{etag}_amber.prepin").is_file():
                        entry["prepin"] = sdir / "resp" / f"{etag}_amber.prepin"
                    if (sdir / "resp" / f"{etag}_amber.frcmod").is_file():
                        entry["frcmod"] = sdir / "resp" / f"{etag}_amber.frcmod"
                    if (sdir / "resp" / f"{etag}_gaff2.frcmod").is_file():
                        entry["gaff2_frcmod"] = sdir / "resp" / f"{etag}_gaff2.frcmod"
            elif ptag:
                pt = str(ptag).strip().upper()
                tdir = REPO_ROOT / "params" / "ncaa" / pt
                if (tdir / f"{pt}.params").is_file():
                    entry["params"] = tdir / f"{pt}.params"
                if (tdir / f"{pt}_rotamers.pdb").is_file():
                    entry["rotamers"] = tdir / f"{pt}_rotamers.pdb"
                if (tdir / f"{pt}_amber.prepin").is_file():
                    entry["prepin"] = tdir / f"{pt}_amber.prepin"
                if (tdir / f"{pt}_amber.frcmod").is_file():
                    entry["frcmod"] = tdir / f"{pt}_amber.frcmod"
                if (tdir / f"{pt}_gaff2.frcmod").is_file():
                    entry["gaff2_frcmod"] = tdir / f"{pt}_gaff2.frcmod"
            else:
                if item.get("params_text"):
                    p = in_dir / f"{etag}.params"
                    p.write_text(str(item["params_text"]), encoding="utf-8")
                    entry["params"] = p
                if item.get("rotamers_text"):
                    r = in_dir / f"{etag}_rotamers.pdb"
                    r.write_text(str(item["rotamers_text"]), encoding="utf-8")
                    entry["rotamers"] = r
                if item.get("prepin_text"):
                    pr = in_dir / f"{etag}_amber.prepin"
                    pr.write_text(str(item["prepin_text"]), encoding="utf-8")
                    entry["prepin"] = pr
                if item.get("frcmod_text"):
                    fr = in_dir / f"{etag}_amber.frcmod"
                    fr.write_text(str(item["frcmod_text"]), encoding="utf-8")
                    entry["frcmod"] = fr
                if item.get("gaff2_frcmod_text"):
                    gf = in_dir / f"{etag}_gaff2.frcmod"
                    gf.write_text(str(item["gaff2_frcmod_text"]), encoding="utf-8")
                    entry["gaff2_frcmod"] = gf
            if any(entry[k] is not None for k in ("params", "prepin", "frcmod")):
                resolved.append(entry)
        return resolved

    # -- PyRosetta Peptide & Macrocycle Bench submission -----------------
    def submit_bench(self, req: dict[str, Any]) -> dict[str, Any]:
        tag = str(req.get("tag", "")).strip().upper()
        if not TAG_RE.match(tag):
            raise ValueError(f"Invalid 3-char residue tag '{tag}'.")

        mode = str(req.get("mode", "linear")).strip().lower()
        if mode not in ("linear", "cyclic"):
            raise ValueError("mode must be 'linear' or 'cyclic'.")

        sequence = str(req.get("sequence", f"ALA-ALA-{tag}-ALA-ALA")).strip()
        if not sequence or len(sequence) > 300:
            raise ValueError("Sequence is required and must be <= 300 characters.")

        n_samples = max(1, min(100, int(req.get("n_samples", 10))))
        relax_repeats = max(1, min(3, int(req.get("relax_repeats", 2))))
        cluster_rmsd = max(0.25, min(10.0, float(req.get("cluster_rmsd", 2.0))))
        seed = int(req.get("seed", 42))
        run_amber = bool(req.get("run_amber", False))
        md_ps = max(0.0, min(50.0, float(req.get("md_ps", 0.0))))

        job_id = f"bench_{tag}_{uuid.uuid4().hex[:8]}"
        workdir = self.jobs_root / job_id
        in_dir = workdir / "inputs"
        out_dir = workdir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        params_path: Path | None = None
        rot_path: Path | None = None
        prepin_path: Path | None = None
        frcmod_path: Path | None = None
        gaff2_frcmod_path: Path | None = None

        source_job_id = req.get("source_job_id")
        published_tag = req.get("published_tag")

        if source_job_id:
            src_dir = self.get_job_dir(str(source_job_id))
            if src_dir is None:
                raise ValueError(f"Unknown source_job_id '{source_job_id}'.")
            cand_p = src_dir / "prototype" / f"{tag}.params"
            if not cand_p.is_file():
                raise ValueError(f"No {tag}.params found in job '{source_job_id}'.")
            params_path = cand_p
            if (src_dir / "prototype" / f"{tag}_rotamers.pdb").is_file():
                rot_path = src_dir / "prototype" / f"{tag}_rotamers.pdb"
            if (src_dir / "resp" / f"{tag}_amber.prepin").is_file():
                prepin_path = src_dir / "resp" / f"{tag}_amber.prepin"
            if (src_dir / "resp" / f"{tag}_amber.frcmod").is_file():
                frcmod_path = src_dir / "resp" / f"{tag}_amber.frcmod"
            if (src_dir / "resp" / f"{tag}_gaff2.frcmod").is_file():
                gaff2_frcmod_path = src_dir / "resp" / f"{tag}_gaff2.frcmod"
        elif published_tag:
            ptag = str(published_tag).strip().upper()
            if not TAG_RE.match(ptag):
                raise ValueError(f"Invalid published_tag '{ptag}'.")
            tdir = REPO_ROOT / "params" / "ncaa" / ptag
            cand_p = tdir / f"{ptag}.params"
            if not cand_p.is_file():
                raise ValueError(f"Published parameter set '{ptag}' not found on worker.")
            params_path = cand_p
            tag = ptag
            if (tdir / f"{ptag}_rotamers.pdb").is_file():
                rot_path = tdir / f"{ptag}_rotamers.pdb"
            if (tdir / f"{ptag}_amber.prepin").is_file():
                prepin_path = tdir / f"{ptag}_amber.prepin"
            if (tdir / f"{ptag}_amber.frcmod").is_file():
                frcmod_path = tdir / f"{ptag}_amber.frcmod"
            if (tdir / f"{ptag}_gaff2.frcmod").is_file():
                gaff2_frcmod_path = tdir / f"{ptag}_gaff2.frcmod"
        elif req.get("params_text"):
            params_path = in_dir / f"{tag}.params"
            params_path.write_text(str(req["params_text"]), encoding="utf-8")
            if req.get("rotamers_text"):
                rot_path = in_dir / f"{tag}_rotamers.pdb"
                rot_path.write_text(str(req["rotamers_text"]), encoding="utf-8")
            if req.get("prepin_text"):
                prepin_path = in_dir / f"{tag}_amber.prepin"
                prepin_path.write_text(str(req["prepin_text"]), encoding="utf-8")
            if req.get("frcmod_text"):
                frcmod_path = in_dir / f"{tag}_amber.frcmod"
                frcmod_path.write_text(str(req["frcmod_text"]), encoding="utf-8")
            if req.get("gaff2_frcmod_text"):
                gaff2_frcmod_path = in_dir / f"{tag}_gaff2.frcmod"
                gaff2_frcmod_path.write_text(str(req["gaff2_frcmod_text"]), encoding="utf-8")
        else:
            raise ValueError("Provide 'source_job_id', 'published_tag', or 'params_text'.")

        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "run_peptide_bench.py"),
            "--params", str(params_path),
            "--tag", tag,
            "--mode", mode,
            "--sequence", sequence,
            "--n-samples", str(n_samples),
            "--relax-repeats", str(relax_repeats),
            "--cluster-rmsd", str(cluster_rmsd),
            "--closure-weight", str(max(1.0, min(20.0, float(req.get("closure_weight", 5.0))))),
            "--cyclic-init", "random" if req.get("cyclic_init") == "random" else "compact_ring",
            "--seed", str(seed),
            "--out-dir", str(out_dir),
        ]
        if req.get("allow_cis_omega"):
            cmd.append("--allow-cis-omega")
        if rot_path:
            cmd += ["--rotamers", str(rot_path)]
        for ex in self._resolve_extra_ncaa_sources(req.get("extra_ncaa_sources"), in_dir, primary_tag=tag):
            if ex["params"]:
                cmd += ["--extra-params", f"{ex['tag']}={ex['params']}"]
            if ex["rotamers"]:
                cmd += ["--extra-rotamers", f"{ex['tag']}={ex['rotamers']}"]
        if run_amber and prepin_path and frcmod_path:
            cmd += ["--prepin", str(prepin_path), "--frcmod", str(frcmod_path), "--run-amber", "--md-ps", str(md_ps)]
            if gaff2_frcmod_path:
                cmd += ["--gaff2-frcmod", str(gaff2_frcmod_path)]

        rec = {
            "job_id": job_id,
            "kind": "bench",
            "tag": tag,
            "workdir": str(out_dir),
            "status": "queued",
            "current_stage": f"pyrosetta_{mode}",
            "stage_statuses": {f"pyrosetta_{mode}": "pending"},
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "logs": [f"[worker] queued bench job {job_id} ({mode} {sequence})"],
            "error": None,
            "cancelled": False,
            "result": None,
        }
        with self.lock:
            self.jobs[job_id] = rec

        t = threading.Thread(
            target=self._exec_bench_job,
            args=(job_id, mode, out_dir, cmd),
            daemon=True,
        )
        t.start()
        return {"job_id": job_id, "status": "queued", "tag": tag}

    def _exec_bench_job(self, job_id: str, mode: str, out_dir: Path, cmd: list[str]) -> None:
        st_key = f"pyrosetta_{mode}"
        with self.sem:
            with self.lock:
                j = self.jobs[job_id]
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["finished_at"] = time.time()
                    return
                j["status"] = "running"
                j["started_at"] = time.time()
                j["stage_statuses"][st_key] = "running"

            rc = self._run_cmd(job_id, cmd, REPO_ROOT)
            res_json = out_dir / "bench_result.json"
            payload: dict[str, Any] | None = None
            if rc == 0 and res_json.is_file():
                bench_data = json.loads(res_json.read_text(encoding="utf-8"))
                cluster_pdbs = {}
                for cl in bench_data.get("clusters", []):
                    cp = out_dir / cl["pdb"]
                    if cp.is_file():
                        cluster_pdbs[cl["pdb"]] = _safe_read_text(cp, max_chars=250_000)
                md_final_txt = _safe_read_text(out_dir / "md_final.pdb", max_chars=250_000)
                payload = {
                    "bench_result": bench_data,
                    "best_pdb_text": _safe_read_text(out_dir / "best_pose.pdb", max_chars=250_000),
                    "cluster_pdbs": cluster_pdbs,
                    "md_final_pdb_text": md_final_txt,
                }

            with self.lock:
                j = self.jobs[job_id]
                j["finished_at"] = time.time()
                j["current_stage"] = None
                j["result"] = payload
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["stage_statuses"][st_key] = "cancelled"
                    j["error"] = "Cancelled by user"
                elif rc == 0 and payload is not None:
                    j["status"] = "completed"
                    j["stage_statuses"][st_key] = "done"
                else:
                    j["status"] = "failed"
                    j["stage_statuses"][st_key] = "failed"
                    j["error"] = f"PyRosetta bench failed (exit {rc})"

    # -- Protein–Peptide Docking & FlexPepDock submission ----------------
    def submit_dock(self, req: dict[str, Any]) -> dict[str, Any]:
        dock_mode = str(req.get("dock_mode", "site")).strip().lower()
        if dock_mode not in ("site", "global", "refine_only"):
            raise ValueError("dock_mode must be 'site', 'global', or 'refine_only'.")
        pep_topo = str(req.get("peptide_topology", "linear")).strip().lower()
        if pep_topo not in ("linear", "cyclic"):
            raise ValueError("peptide_topology must be 'linear' or 'cyclic'.")

        tag_raw = req.get("tag")
        tag = str(tag_raw).strip().upper() if tag_raw else None
        if tag and not TAG_RE.match(tag):
            raise ValueError(f"Invalid 3-char residue tag '{tag}'.")

        job_id = f"dock_{tag or 'PEP'}_{uuid.uuid4().hex[:8]}"
        workdir = self.jobs_root / job_id
        in_dir = workdir / "inputs"
        out_dir = workdir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "run_docking_flexpepdock.py"),
            "--dock-mode", dock_mode,
            "--peptide-topology", pep_topo,
            "--peptide-chain", str(req.get("peptide_chain", "P")).strip().upper()[:1] or "P",
            "--n-global", str(max(2, min(48, int(req.get("n_global", 12))))),
            "--n-decoys", str(max(1, min(20, int(req.get("n_decoys", 4))))),
            "--top-k-refine", str(max(1, min(10, int(req.get("top_k_refine", 3))))),
            "--rot-sigma", str(max(0.0, min(180.0, float(req.get("rot_sigma", 180.0))))),
            "--trans-sigma", str(max(0.0, min(20.0, float(req.get("trans_sigma", 2.5))))),
            "--site-radius", str(max(3.5, min(25.0, float(req.get("site_radius", 8.0))))),
            "--pocket-offset", str(max(2.0, min(20.0, float(req.get("pocket_offset", 6.5))))),
            "--surface-offset", str(max(2.0, min(25.0, float(req.get("surface_offset", 7.5))))),
            "--seed", str(int(req.get("seed", 42))),
            "--out-dir", str(out_dir),
        ]
        if req.get("skip_dockmcm"):
            cmd.append("--skip-dockmcm")
        if req.get("run_flexpepdock", False):
            cmd.append("--run-flexpepdock")
        else:
            cmd.append("--no-flexpepdock")
        if req.get("site_residues"):
            cmd += ["--site-residues", str(req["site_residues"])[:200]]
        if req.get("site_xyz"):
            cmd += ["--site-xyz", str(req["site_xyz"])[:100]]
        if req.get("receptor_chains"):
            cmd += ["--receptor-chains", str(req["receptor_chains"])[:40]]

        # Resolve receptor / complex PDB
        if req.get("complex_pdb_text"):
            cp = in_dir / "input_complex.pdb"
            cp.write_text(str(req["complex_pdb_text"]), encoding="utf-8")
            cmd += ["--complex-pdb", str(cp)]
        elif req.get("demo_receptor"):
            cmd.append("--demo-receptor")
        elif req.get("receptor_pdb_text"):
            rp = in_dir / "input_receptor.pdb"
            rp.write_text(str(req["receptor_pdb_text"]), encoding="utf-8")
            cmd += ["--receptor-pdb", str(rp)]
        else:
            raise ValueError("Provide 'demo_receptor', 'receptor_pdb_text', or 'complex_pdb_text'.")

        # Resolve peptide source (if not using pre-assembled complex)
        if not req.get("complex_pdb_text"):
            if req.get("peptide_source_job_id"):
                sdir = self.get_job_dir(str(req["peptide_source_job_id"]))
                if sdir is None or not (sdir / "best_pose.pdb").is_file():
                    raise ValueError(f"No best_pose.pdb found in bench job '{req['peptide_source_job_id']}'.")
                cmd += ["--peptide-pdb", str(sdir / "best_pose.pdb")]
            elif req.get("peptide_pdb_text"):
                pp = in_dir / "input_peptide.pdb"
                pp.write_text(str(req["peptide_pdb_text"]), encoding="utf-8")
                cmd += ["--peptide-pdb", str(pp)]
            elif req.get("peptide_sequence"):
                cmd += ["--peptide-sequence", str(req["peptide_sequence"])[:300]]
            else:
                raise ValueError("Provide 'peptide_source_job_id', 'peptide_pdb_text', or 'peptide_sequence'.")

        # Resolve optional ncAA params + rotamers
        params_path: Path | None = None
        rot_path: Path | None = None
        if req.get("params_source_job_id") and tag:
            pdir = self.get_job_dir(str(req["params_source_job_id"]))
            if pdir and (pdir / "prototype" / f"{tag}.params").is_file():
                params_path = pdir / "prototype" / f"{tag}.params"
                if (pdir / "prototype" / f"{tag}_rotamers.pdb").is_file():
                    rot_path = pdir / "prototype" / f"{tag}_rotamers.pdb"
        elif req.get("published_tag"):
            ptag = str(req["published_tag"]).strip().upper()
            if TAG_RE.match(ptag):
                tdir = REPO_ROOT / "params" / "ncaa" / ptag
                if (tdir / f"{ptag}.params").is_file():
                    params_path = tdir / f"{ptag}.params"
                    tag = ptag
                    if (tdir / f"{ptag}_rotamers.pdb").is_file():
                        rot_path = tdir / f"{ptag}_rotamers.pdb"
        elif req.get("params_text") and tag:
            params_path = in_dir / f"{tag}.params"
            params_path.write_text(str(req["params_text"]), encoding="utf-8")
            if req.get("rotamers_text"):
                rot_path = in_dir / f"{tag}_rotamers.pdb"
                rot_path.write_text(str(req["rotamers_text"]), encoding="utf-8")

        if params_path:
            cmd += ["--params", str(params_path)]
        if rot_path:
            cmd += ["--rotamers", str(rot_path)]
        if tag:
            cmd += ["--tag", tag]
        for ex in self._resolve_extra_ncaa_sources(req.get("extra_ncaa_sources"), in_dir, primary_tag=tag):
            if ex["params"]:
                cmd += ["--extra-params", f"{ex['tag']}={ex['params']}"]
                cmd += ["--extra-tag", ex["tag"]]
            if ex["rotamers"]:
                cmd += ["--extra-rotamers", f"{ex['tag']}={ex['rotamers']}"]

        rec = {
            "job_id": job_id,
            "kind": "dock",
            "tag": tag or "PEP",
            "workdir": str(out_dir),
            "status": "queued",
            "current_stage": f"dock_{dock_mode}",
            "stage_statuses": {f"dock_{dock_mode}": "pending"},
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "logs": [f"[worker] queued docking job {job_id} (mode={dock_mode}, topo={pep_topo})"],
            "error": None,
            "cancelled": False,
            "result": None,
        }
        with self.lock:
            self.jobs[job_id] = rec

        t = threading.Thread(
            target=self._exec_dock_job,
            args=(job_id, dock_mode, out_dir, cmd),
            daemon=True,
        )
        t.start()
        return {"job_id": job_id, "status": "queued", "tag": tag or "PEP"}

    def _exec_dock_job(self, job_id: str, dock_mode: str, out_dir: Path, cmd: list[str]) -> None:
        st_key = f"dock_{dock_mode}"
        with self.sem:
            with self.lock:
                j = self.jobs[job_id]
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["finished_at"] = time.time()
                    return
                j["status"] = "running"
                j["started_at"] = time.time()
                j["stage_statuses"][st_key] = "running"

            rc = self._run_cmd(job_id, cmd, REPO_ROOT)
            res_json = out_dir / "dock_result.json"
            payload: dict[str, Any] | None = None
            if rc == 0 and res_json.is_file():
                ddata = json.loads(res_json.read_text(encoding="utf-8"))
                model_pdbs = {}
                for row in ddata.get("models", [])[:10]:
                    mp = out_dir / row["pdb"]
                    if mp.is_file():
                        model_pdbs[row["pdb"]] = _safe_read_text(mp, max_chars=450_000)
                payload = {
                    "dock_result": ddata,
                    "best_complex_pdb_text": _safe_read_text(out_dir / "best_complex.pdb", max_chars=450_000),
                    "model_pdbs": model_pdbs,
                }

            with self.lock:
                j = self.jobs[job_id]
                j["finished_at"] = time.time()
                j["current_stage"] = None
                j["result"] = payload
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["stage_statuses"][st_key] = "cancelled"
                    j["error"] = "Cancelled by user"
                elif rc == 0 and payload is not None:
                    j["status"] = "completed"
                    j["stage_statuses"][st_key] = "done"
                else:
                    j["status"] = "failed"
                    j["stage_statuses"][st_key] = "failed"
                    j["error"] = f"Docking/FlexPepDock failed (exit {rc})"

    # -- Complex OpenMM GBn2 MD Relaxation submission --------------------
    def submit_complex_md(self, req: dict[str, Any]) -> dict[str, Any]:
        pep_topo = str(req.get("peptide_topology", "linear")).strip().lower()
        if pep_topo not in ("linear", "cyclic"):
            raise ValueError("peptide_topology must be 'linear' or 'cyclic'.")
        pep_chain = str(req.get("peptide_chain", "P")).strip().upper()[:1] or "P"
        tag_raw = req.get("tag")
        tag = str(tag_raw).strip().upper() if tag_raw else None
        if tag and not TAG_RE.match(tag):
            raise ValueError(f"Invalid 3-char residue tag '{tag}'.")

        job_id = f"cplxmd_{tag or 'PEP'}_{uuid.uuid4().hex[:8]}"
        workdir = self.jobs_root / job_id
        in_dir = workdir / "inputs"
        out_dir = workdir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        complex_path: Path | None = None
        if req.get("fpd_job_id"):
            fdir = self.get_job_dir(str(req["fpd_job_id"]))
            if fdir is None or not (fdir / "best_refined_complex.pdb").is_file():
                raise ValueError(f"No best_refined_complex.pdb found in FlexPepDock job '{req['fpd_job_id']}'.")
            complex_path = fdir / "best_refined_complex.pdb"
        elif req.get("dock_job_id"):
            ddir = self.get_job_dir(str(req["dock_job_id"]))
            if ddir is None or not (ddir / "best_complex.pdb").is_file():
                raise ValueError(f"No best_complex.pdb found in docking job '{req['dock_job_id']}'.")
            complex_path = ddir / "best_complex.pdb"
        elif req.get("complex_pdb_text"):
            complex_path = in_dir / "complex.pdb"
            complex_path.write_text(str(req["complex_pdb_text"]), encoding="utf-8")
        else:
            raise ValueError("Provide 'fpd_job_id', 'dock_job_id', or 'complex_pdb_text'.")

        prepin_path: Path | None = None
        frcmod_path: Path | None = None
        gaff2_path: Path | None = None

        if req.get("params_source_job_id") and tag:
            pdir = self.get_job_dir(str(req["params_source_job_id"]))
            if pdir:
                if (pdir / "resp" / f"{tag}_amber.prepin").is_file():
                    prepin_path = pdir / "resp" / f"{tag}_amber.prepin"
                if (pdir / "resp" / f"{tag}_amber.frcmod").is_file():
                    frcmod_path = pdir / "resp" / f"{tag}_amber.frcmod"
                if (pdir / "resp" / f"{tag}_gaff2.frcmod").is_file():
                    gaff2_path = pdir / "resp" / f"{tag}_gaff2.frcmod"
        elif req.get("published_tag"):
            ptag = str(req["published_tag"]).strip().upper()
            if TAG_RE.match(ptag):
                tdir = REPO_ROOT / "params" / "ncaa" / ptag
                if (tdir / f"{ptag}_amber.prepin").is_file():
                    prepin_path = tdir / f"{ptag}_amber.prepin"
                if (tdir / f"{ptag}_amber.frcmod").is_file():
                    frcmod_path = tdir / f"{ptag}_amber.frcmod"
                if (tdir / f"{ptag}_gaff2.frcmod").is_file():
                    gaff2_path = tdir / f"{ptag}_gaff2.frcmod"
        else:
            if req.get("prepin_text"):
                prepin_path = in_dir / f"{tag or 'NCAA'}_amber.prepin"
                prepin_path.write_text(str(req["prepin_text"]), encoding="utf-8")
            if req.get("frcmod_text"):
                frcmod_path = in_dir / f"{tag or 'NCAA'}_amber.frcmod"
                frcmod_path.write_text(str(req["frcmod_text"]), encoding="utf-8")
            if req.get("gaff2_frcmod_text"):
                gaff2_path = in_dir / f"{tag or 'NCAA'}_gaff2.frcmod"
                gaff2_path.write_text(str(req["gaff2_frcmod_text"]), encoding="utf-8")

        solvent_model = str(req.get("solvent_model", "explicit_tip3p")).strip().lower()
        if solvent_model not in ("explicit_tip3p", "implicit_gbn2"):
            raise ValueError("solvent_model must be 'explicit_tip3p' or 'implicit_gbn2'.")
        platform_req = str(req.get("platform", "auto")).strip() or "auto"
        if platform_req not in ("auto", "CUDA", "OpenCL", "CPU"):
            platform_req = "auto"

        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "run_complex_md.py"),
            "--complex-pdb", str(complex_path),
            "--peptide-chain", pep_chain,
            "--peptide-topology", pep_topo,
            "--solvent-model", solvent_model,
            "--box-pad-a", str(max(6.0, min(20.0, float(req.get("box_pad_a", 10.0))))),
            "--ionic-strength-m", str(max(0.0, min(1.0, float(req.get("ionic_strength_m", 0.15))))),
            "--platform", platform_req,
            "--md-ps", str(max(0.0, min(1000.0, float(req.get("md_ps", 10.0))))),
            "--temperature-k", str(max(100.0, min(500.0, float(req.get("temperature_k", 300.0))))),
            "--receptor-restraint-k", str(max(0.0, min(20.0, float(req.get("receptor_restraint_k", 1.0))))),
            "--out-dir", str(out_dir),
        ]
        if tag:
            cmd += ["--tag", tag]
        if prepin_path:
            cmd += ["--prepin", str(prepin_path)]
        if frcmod_path:
            cmd += ["--frcmod", str(frcmod_path)]
        if gaff2_path:
            cmd += ["--gaff2-frcmod", str(gaff2_path)]
        for ex in self._resolve_extra_ncaa_sources(req.get("extra_ncaa_sources"), in_dir, primary_tag=tag):
            if ex["prepin"]:
                cmd += ["--extra-prepin", str(ex["prepin"])]
            if ex["frcmod"]:
                cmd += ["--extra-frcmod", str(ex["frcmod"])]
            if ex["gaff2_frcmod"]:
                cmd += ["--extra-gaff2-frcmod", str(ex["gaff2_frcmod"])]

        st_key = "openmm_tip3p_md" if solvent_model == "explicit_tip3p" else "openmm_gbn2_md"
        rec = {
            "job_id": job_id,
            "kind": "complex_md",
            "tag": tag or "PEP",
            "workdir": str(out_dir),
            "status": "queued",
            "current_stage": st_key,
            "stage_statuses": {st_key: "pending"},
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "logs": [f"[worker] queued complex MD job {job_id} (solvent={solvent_model}, topo={pep_topo})"],
            "error": None,
            "cancelled": False,
            "result": None,
        }
        with self.lock:
            self.jobs[job_id] = rec

        t = threading.Thread(
            target=self._exec_complex_md_job,
            args=(job_id, st_key, out_dir, cmd),
            daemon=True,
        )
        t.start()
        return {"job_id": job_id, "status": "queued", "tag": tag or "PEP"}

    def _exec_complex_md_job(self, job_id: str, st_key: str, out_dir: Path, cmd: list[str]) -> None:
        with self.sem:
            with self.lock:
                j = self.jobs[job_id]
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["finished_at"] = time.time()
                    return
                j["status"] = "running"
                j["started_at"] = time.time()
                j["stage_statuses"][st_key] = "running"

            rc = self._run_cmd(job_id, cmd, REPO_ROOT)
            res_json = out_dir / "complex_md_result.json"
            payload: dict[str, Any] | None = None
            if res_json.is_file():
                mdata = json.loads(res_json.read_text(encoding="utf-8"))
                payload = {
                    "complex_md_result": mdata,
                    "minimized_pdb_text": _safe_read_text(out_dir / "complex_md_minimized.pdb", max_chars=450_000),
                    "final_pdb_text": _safe_read_text(out_dir / "complex_md_final.pdb", max_chars=450_000),
                    "standalone_script_text": _safe_read_text(out_dir / "run_openmm_explicit.py", max_chars=50_000),
                }

            with self.lock:
                j = self.jobs[job_id]
                j["finished_at"] = time.time()
                j["current_stage"] = None
                j["result"] = payload
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["stage_statuses"][st_key] = "cancelled"
                    j["error"] = "Cancelled by user"
                elif rc == 0 and payload is not None and payload["complex_md_result"].get("ok"):
                    j["status"] = "completed"
                    j["stage_statuses"][st_key] = "done"
                else:
                    j["status"] = "failed"
                    j["stage_statuses"][st_key] = "failed"
                    err_detail = (payload or {}).get("complex_md_result", {}).get("error") or f"Complex MD failed (exit {rc})"
                    j["error"] = err_detail

    # -- Dedicated Step 4 FlexPepDock Refinement submission --------------
    def submit_flexpepdock(self, req: dict[str, Any]) -> dict[str, Any]:
        pep_topo = str(req.get("peptide_topology", "linear")).strip().lower()
        if pep_topo not in ("linear", "cyclic"):
            raise ValueError("peptide_topology must be 'linear' or 'cyclic'.")
        pep_chain = str(req.get("peptide_chain", "P")).strip().upper()[:1] or "P"
        tag_raw = req.get("tag")
        tag = str(tag_raw).strip().upper() if tag_raw else None
        if tag and not TAG_RE.match(tag):
            raise ValueError(f"Invalid 3-char residue tag '{tag}'.")

        job_id = f"fpd_{tag or 'PEP'}_{uuid.uuid4().hex[:8]}"
        workdir = self.jobs_root / job_id
        in_dir = workdir / "inputs"
        out_dir = workdir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        complex_path: Path | None = None
        if req.get("dock_job_id"):
            ddir = self.get_job_dir(str(req["dock_job_id"]))
            model_name = Path(str(req.get("dock_model_pdb") or "best_complex.pdb")).name
            if ddir is None or not (ddir / model_name).is_file():
                raise ValueError(f"No '{model_name}' found in docking job '{req['dock_job_id']}'.")
            complex_path = ddir / model_name
        elif req.get("complex_pdb_text"):
            complex_path = in_dir / "input_complex.pdb"
            complex_path.write_text(str(req["complex_pdb_text"]), encoding="utf-8")
        else:
            raise ValueError("Provide 'dock_job_id' or 'complex_pdb_text'.")

        params_path: Path | None = None
        rot_path: Path | None = None
        if req.get("params_source_job_id") and tag:
            pdir = self.get_job_dir(str(req["params_source_job_id"]))
            if pdir and (pdir / "prototype" / f"{tag}.params").is_file():
                params_path = pdir / "prototype" / f"{tag}.params"
                if (pdir / "prototype" / f"{tag}_rotamers.pdb").is_file():
                    rot_path = pdir / "prototype" / f"{tag}_rotamers.pdb"
        elif req.get("published_tag"):
            ptag = str(req["published_tag"]).strip().upper()
            if TAG_RE.match(ptag):
                tdir = REPO_ROOT / "params" / "ncaa" / ptag
                if (tdir / f"{ptag}.params").is_file():
                    params_path = tdir / f"{ptag}.params"
                    tag = ptag
                    if (tdir / f"{ptag}_rotamers.pdb").is_file():
                        rot_path = tdir / f"{ptag}_rotamers.pdb"
        elif req.get("params_text") and tag:
            params_path = in_dir / f"{tag}.params"
            params_path.write_text(str(req["params_text"]), encoding="utf-8")
            if req.get("rotamers_text"):
                rot_path = in_dir / f"{tag}_rotamers.pdb"
                rot_path.write_text(str(req["rotamers_text"]), encoding="utf-8")

        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "run_flexpepdock.py"),
            "--complex-pdb", str(complex_path),
            "--peptide-chain", pep_chain,
            "--peptide-topology", pep_topo,
            "--n-struct", str(max(1, min(20, int(req.get("n_struct", 4))))),
            "--rb-rot-size", str(max(0.0, min(90.0, float(req.get("rb_rot_size", 5.0))))),
            "--rb-trans-size", str(max(0.0, min(10.0, float(req.get("rb_trans_size", 1.0))))),
            "--cyclic-closure-weight", str(max(1.0, min(20.0, float(req.get("cyclic_closure_weight", 5.0))))),
            "--interface-relax-radius", str(max(4.0, min(14.0, float(req.get("interface_relax_radius", 8.0))))),
            "--seed", str(int(req.get("seed", 42))),
            "--out-dir", str(out_dir),
        ]
        if req.get("lowres_preoptimize"):
            cmd.append("--lowres-preoptimize")
        if req.get("min_receptor_bb"):
            cmd.append("--min-receptor-bb")
        if not req.get("ex1", True):
            cmd.append("--no-ex1")
        if not req.get("ex2aro", True):
            cmd.append("--no-ex2aro")
        if not req.get("use_input_sc", True):
            cmd.append("--no-use-input-sc")
        if params_path:
            cmd += ["--params", str(params_path)]
        if rot_path:
            cmd += ["--rotamers", str(rot_path)]
        if tag:
            cmd += ["--tag", tag]
        for ex in self._resolve_extra_ncaa_sources(req.get("extra_ncaa_sources"), in_dir, primary_tag=tag):
            if ex["params"]:
                cmd += ["--extra-params", f"{ex['tag']}={ex['params']}"]
                cmd += ["--extra-tag", ex["tag"]]
            if ex["rotamers"]:
                cmd += ["--extra-rotamers", f"{ex['tag']}={ex['rotamers']}"]

        rec = {
            "job_id": job_id,
            "kind": "flexpepdock",
            "tag": tag or "PEP",
            "workdir": str(out_dir),
            "status": "queued",
            "current_stage": "flexpepdock_refine",
            "stage_statuses": {"flexpepdock_refine": "pending"},
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "logs": [f"[worker] queued FlexPepDock job {job_id} (topo={pep_topo}, n_struct={req.get('n_struct', 4)})"],
            "error": None,
            "cancelled": False,
            "result": None,
        }
        with self.lock:
            self.jobs[job_id] = rec

        t = threading.Thread(
            target=self._exec_flexpepdock_job,
            args=(job_id, out_dir, cmd),
            daemon=True,
        )
        t.start()
        return {"job_id": job_id, "status": "queued", "tag": tag or "PEP"}

    def _exec_flexpepdock_job(self, job_id: str, out_dir: Path, cmd: list[str]) -> None:
        st_key = "flexpepdock_refine"
        with self.sem:
            with self.lock:
                j = self.jobs[job_id]
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["finished_at"] = time.time()
                    return
                j["status"] = "running"
                j["started_at"] = time.time()
                j["stage_statuses"][st_key] = "running"

            rc = self._run_cmd(job_id, cmd, REPO_ROOT)
            res_json = out_dir / "fpd_result.json"
            payload: dict[str, Any] | None = None
            if rc == 0 and res_json.is_file():
                fdata = json.loads(res_json.read_text(encoding="utf-8"))
                model_pdbs = {}
                for row in fdata.get("models", [])[:10]:
                    mp = out_dir / row["pdb"]
                    if mp.is_file():
                        model_pdbs[row["pdb"]] = _safe_read_text(mp, max_chars=450_000)
                payload = {
                    "fpd_result": fdata,
                    "best_refined_pdb_text": _safe_read_text(out_dir / "best_refined_complex.pdb", max_chars=450_000),
                    "model_pdbs": model_pdbs,
                }

            with self.lock:
                j = self.jobs[job_id]
                j["finished_at"] = time.time()
                j["current_stage"] = None
                j["result"] = payload
                if j["cancelled"]:
                    j["status"] = "cancelled"
                    j["stage_statuses"][st_key] = "cancelled"
                    j["error"] = "Cancelled by user"
                elif rc == 0 and payload is not None:
                    j["status"] = "completed"
                    j["stage_statuses"][st_key] = "done"
                else:
                    j["status"] = "failed"
                    j["stage_statuses"][st_key] = "failed"
                    j["error"] = f"FlexPepDock failed (exit {rc})"


def make_handler(token: str, manager: JobManager, caps_cache: dict[str, Any]):
    class WorkerHandler(BaseHTTPRequestHandler):
        server_version = "RosettaLocalWorker/1.0"

        def log_message(self, fmt: str, *args) -> None:
            print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, data: bytes, ctype: str, filename: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def _check_auth(self) -> bool:
            hdr = self.headers.get("Authorization", "")
            if not hdr.startswith("Bearer "):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Missing Bearer token"})
                return False
            supplied = hdr[len("Bearer "):].strip()
            if not hmac.compare_digest(supplied, token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Bearer token"})
                return False
            return True

        def _read_json_body(self) -> dict[str, Any]:
            cl = int(self.headers.get("Content-Length", "0"))
            if cl <= 0:
                return {}
            if cl > MAX_BODY_BYTES:
                raise ValueError(f"Request body too large ({cl} > {MAX_BODY_BYTES} bytes)")
            raw = self.rfile.read(cl)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "auth_required": True})
                return
            if not self._check_auth():
                return

            if path == "/capabilities":
                resp = dict(caps_cache)
                resp["active_jobs"] = manager.active_count()
                self._send_json(HTTPStatus.OK, resp)
                return

            if path == "/jobs":
                self._send_json(HTTPStatus.OK, {"jobs": manager.list_jobs()})
                return

            m_zip = re.match(r"^/jobs/([A-Za-z0-9_\-]+)/bundle\.zip$", path)
            if m_zip:
                jid = m_zip.group(1)
                jdir = manager.get_job_dir(jid)
                if jdir is None or not jdir.is_dir():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job '{jid}' not found"})
                    return
                zbytes = _zip_dir_bytes(jdir)
                self._send_bytes(HTTPStatus.OK, zbytes, "application/zip", filename=f"{jid}.zip")
                return

            m_job = re.match(r"^/jobs/([A-Za-z0-9_\-]+)$", path)
            if m_job:
                jid = m_job.group(1)
                info = manager.get_job(jid)
                if info is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job '{jid}' not found"})
                    return
                self._send_json(HTTPStatus.OK, info)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint '{path}'"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            path = urlparse(self.path).path.rstrip("/")
            try:
                body = self._read_json_body()
                if path == "/jobs/pipeline":
                    out = manager.submit_pipeline(body)
                    self._send_json(HTTPStatus.ACCEPTED, out)
                    return
                if path == "/jobs/bench":
                    out = manager.submit_bench(body)
                    self._send_json(HTTPStatus.ACCEPTED, out)
                    return
                if path == "/jobs/dock":
                    out = manager.submit_dock(body)
                    self._send_json(HTTPStatus.ACCEPTED, out)
                    return
                if path == "/jobs/flexpepdock":
                    out = manager.submit_flexpepdock(body)
                    self._send_json(HTTPStatus.ACCEPTED, out)
                    return
                if path == "/jobs/complex_md":
                    out = manager.submit_complex_md(body)
                    self._send_json(HTTPStatus.ACCEPTED, out)
                    return
                m_cancel = re.match(r"^/jobs/([A-Za-z0-9_\-]+)/cancel$", path)
                if m_cancel:
                    ok = manager.cancel_job(m_cancel.group(1))
                    self._send_json(HTTPStatus.OK, {"cancelled": ok})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint '{path}'"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return WorkerHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    jobs_root: Path | None = None,
    qm_env: str = "ncaa-qm",
    max_concurrent: int = 2,
    allow_publish: bool = False,
) -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    tok = token or os.environ.get("NCAA_WORKER_TOKEN") or secrets.token_urlsafe(32)
    root = (jobs_root or (Path.home() / "ncaa_work" / "_remote_jobs")).expanduser()
    caps = detect_worker_capabilities(qm_env=qm_env, allow_publish=allow_publish)
    caps["max_concurrent"] = max_concurrent
    mgr = JobManager(root, qm_env=qm_env, max_concurrent=max_concurrent, allow_publish=allow_publish)
    handler_cls = make_handler(tok, mgr, caps)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    return httpd, tok, caps


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the local/Ubuntu compute worker for split Streamlit Cloud execution."
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1 for Cloudflare Tunnel)")
    ap.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765)")
    ap.add_argument("--token", default=None, help="Bearer token (or set NCAA_WORKER_TOKEN; auto-generated if omitted)")
    ap.add_argument("--jobs-root", default=None, help="Job workspace root (default: ~/ncaa_work/_remote_jobs)")
    ap.add_argument("--qm-env", default="ncaa-qm", help="Conda env name containing Psi4")
    ap.add_argument("--max-concurrent", type=int, default=2, help="Max concurrent PyRosetta/Psi4 jobs")
    ap.add_argument("--allow-publish", action="store_true", help="Allow remote jobs to run the publish stage into repo")
    args = ap.parse_args()

    httpd, tok, caps = create_server(
        host=args.host,
        port=args.port,
        token=args.token,
        jobs_root=Path(args.jobs_root) if args.jobs_root else None,
        qm_env=args.qm_env,
        max_concurrent=args.max_concurrent,
        allow_publish=args.allow_publish,
    )
    actual_port = httpd.server_address[1]
    print("=" * 72)
    print("  Rosetta-ncAA-MD-Streamlit Compute Worker READY")
    print("=" * 72)
    print(f"  Listening on : http://{args.host}:{actual_port}")
    print(f"  Bearer token : {tok}")
    print(f"  Full local   : {caps['full_local']} (PyRosetta={caps['pyrosetta']}, Psi4={caps['psi4']}, Amber={caps['amber_all']}, OpenMM={caps['openmm']})")
    print(f"  Allow publish: {caps['allow_publish']}")
    print()
    print("  Expose securely to Streamlit Cloud (in Terminal 2):")
    print(f"    ssh -p 443 -R0:127.0.0.1:{actual_port} a.pinggy.io")
    print(f"    # (or: bash cloud_local_split/02_start_tunnel_pinggy.sh {actual_port})")
    print("  Verify with `curl -i https://<printed-url>/health`, then paste the URL")
    print("  + Bearer token into Streamlit sidebar -> 'Remote Compute Backend'.")
    print("  Full guide & troubleshooting: cloud_local_split/guide/README.md")
    print("=" * 72, flush=True)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down worker...")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
