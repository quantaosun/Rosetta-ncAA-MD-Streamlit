#!/usr/bin/env python3
"""
Automated general-purpose ncAA regression suite (stdlib unittest — runs with
no extra dependencies in the `rosetta` conda environment).

Tests:
  1. Residue-agnostic preflight (positive & negative controls across classes).
  2. 3D chirality (CORN rule / signed volume) & backbone ICOOR checks.
  3. Fixed 4-char ATOM width renaming (2->4 char) & exact zero-drift charge sync.
  4. Fastbin Stage-2 RDKit symmetry equivalencing + 2I5 ESP header + Bohr qout.
  5. AMBER frcmod ff14SB canonical prmtop bit-for-bit non-overwrite check.
  6. Multi-family end-to-end PyRosetta linear + head-to-tail cyclic peptide
     integration across neutral aromatic ether, cationic +1, saturated ring,
     D-amino acid, and side-chain N-methylamide (deprotection safety).
  7. Streamlit app.py syntax & module-load sanity check.

Run:
  /opt/homebrew/Caskroom/miniforge/base/envs/rosetta/bin/python -m unittest -v tests/test_ncaa_pipeline.py
"""

from __future__ import annotations

import pathlib
import py_compile
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "ncaa"
FASTBIN = SCRIPTS / "fastbin"
for p in (str(SCRIPTS), str(FASTBIN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit_params_chemistry as apc  # noqa: E402
import filter_amber_frcmod as faf  # noqa: E402
import ncaa_pipeline as ncaa  # noqa: E402
import preflight as pf  # noqa: E402
import py_resp as fast_pyresp  # noqa: E402
import pyresp_gen as fast_gen  # noqa: E402
import rename_rosetta_params_atoms as ren  # noqa: E402
import sync_params_charges as spc  # noqa: E402


class TestPreflightAndGeometry(unittest.TestCase):
    def test_positive_diverse_ncaa_families(self):
        cases = [
            ("XIP", "N[C@@H](Cc1ccc(I)cc1)C(=O)O", None, "def2-SVP", True),
            ("XKS", "N[C@@H](CCCC[NH3+])C(=O)O", 1, "6-31G*", True),
            ("XAD", "N[C@@H](CCCC(=O)[O-])C(=O)O", -1, "6-31G*", True),
            ("XBP", "N[C@@H](Cc1ccc(B(O)O)cc1)C(=O)O", 0, "6-31G*", False),
            ("XCH", "N[C@@H](CC1CCCCC1)C(=O)O", 0, "6-31G*", True),
            ("XAM", "N[C@@H](CC(=O)NC)C(=O)O", 0, "6-31G*", True),
            ("XSI", "N[C@@H](C[Si](C)(C)C)C(=O)O", 0, "6-31G*", True),
        ]
        for tag, smi, chg, exp_basis, exp_mmff in cases:
            with self.subTest(tag=tag):
                rep = pf.run_preflight(smi, name=tag, charge=chg)
                self.assertTrue(rep.ok, f"{tag} failed preflight: {rep.errors}")
                self.assertEqual(rep.scaffold["scaffold_class"], "ALPHA_AA")
                self.assertEqual(rep.engines["recommended_esp_basis"], exp_basis)
                self.assertEqual(rep.engines["rdkit_mmff94s"], exp_mmff)

    def test_negative_controls_fail_fast(self):
        bad_cases = [
            ("ALA", "N[C@@H](C)C(=O)O", 0),                  # canonical name collision
            ("X1", "N[C@@H](C)C(=O)O", 0),                   # invalid length
            ("XSE", "N[C@@H](C[SeH])C(=O)O", 0),             # unsupported Se
            ("XAB", "CC(C)(N)C(=O)O", 0),                    # Aib Class 2
            ("XNM", "CN[C@@H](C)C(=O)O", 0),                 # N-Me Class 2
            ("XZW", "[NH3+][C@@H](C)C(=O)[O-]", 0),          # zwitterion
            ("XCM", "N[C@@H](CCCC[NH3+])C(=O)O", 0),         # charge mismatch (+1 vs 0)
            ("XSL", "N[C@@H](CCCC[NH3+])C(=O)O.[Cl-]", 0),   # multi-fragment salt
        ]
        for tag, smi, chg in bad_cases:
            with self.subTest(tag=tag):
                rep = pf.run_preflight(smi, name=tag, charge=chg)
                self.assertFalse(rep.ok, f"Expected {tag} to fail preflight")
                self.assertTrue(len(rep.errors) >= 1)

    def test_legacy_3ym_defects_detected(self):
        sdf = REPO / "params/ncaa/3YM/3YM.sdf"
        prm = REPO / "params/ncaa/3YM/3YM.params"
        if not (sdf.exists() and prm.exists()):
            self.skipTest("legacy 3YM fixture absent")
        g_sdf = pf.check_sdf_backbone_geometry(sdf, expected_chirality="L")
        self.assertFalse(g_sdf["ok"])
        self.assertEqual(g_sdf["chirality_3d"]["chirality"], "D")
        self.assertLess(g_sdf["angle_N_CA_C"], 100.0)


class TestRenameAndChargeSync(unittest.TestCase):
    def test_fixed_4char_atom_width_and_directives(self):
        prm_src = REPO / "params/ncaa/3YM/3YM.params"
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "TEST.params"
            shutil.copy2(prm_src, p)
            ren.rewrite_params(str(p), {"C2": "C2XX", "CB": "CBXX"})
            txt = p.read_text()
            self.assertIn("ATOM C2XX", txt)
            self.assertIn("FIRST_SIDECHAIN_ATOM CBXX", txt)
            self.assertIn("NBR_ATOM CBXX", txt)

    def test_charge_sync_exact_integer_and_strict_mismatch(self):
        prm_src = REPO / "params/ncaa/3YM/3YM.params"
        prepin_src = REPO / "params/ncaa/3YM/3YM_amber.prepin"
        charges, total = spc.read_prepin_charges(str(prepin_src))
        new_text, rep = spc.sync_text(prm_src.read_text(), charges, target_charge=0)
        self.assertEqual(rep["missing_in_params"], [])
        self.assertEqual(rep["missing_in_prepin"], [])
        self.assertAlmostEqual(rep["params_charge_sum"], 0.0, places=5)

        # Drop one atom from charges -> must report missing_in_prepin
        charges_bad = dict(charges)
        charges_bad.pop("OG")
        _, rep_bad = spc.sync_text(prm_src.read_text(), charges_bad, target_charge=0)
        self.assertEqual(rep_bad["missing_in_prepin"], ["OG"])


class TestFastbinRespFixes(unittest.TestCase):
    def test_stage2_rdkit_symmetry_equivalences_methyl_and_methylene(self):
        sdf = REPO / "params/ncaa/3YM/3YM.sdf"
        ivary = fast_gen.compute_stage2_ivary(str(sdf), 37)
        # In 3YM.sdf (0-based): 1HB=15, 2HB=16; 1H2=21, 2H2=22, 3H2=23
        self.assertEqual(ivary[15], 0)
        self.assertEqual(ivary[16], 16)  # 2HB tied to 1HB (1-based 16)
        self.assertEqual(ivary[21], 0)
        self.assertEqual(ivary[22], 22)  # 2H2 tied to 1H2 (1-based 22)
        self.assertEqual(ivary[23], 22)  # 3H2 tied to 1H2 (1-based 22)

    def test_2i5_header_parser_handles_5digit_nesp(self):
        self.assertEqual(fast_pyresp._parse_esp_header("   3712345"), (37, 12345))
        self.assertEqual(fast_pyresp._parse_esp_header("   37 4796"), (37, 4796))

    def test_write_qout_scales_coordinates_to_bohr(self):
        blocks = [(1, 0, [["1.0", "2.0", "3.0"]], [])]
        rows = [(1, 6, 0, 0.1)]
        with tempfile.TemporaryDirectory() as td:
            qout = pathlib.Path(td) / "test.qin"
            fast_pyresp.write_qout(str(qout), rows, blocks, 1, coord_scale=fast_pyresp.ANG_TO_BOHR)
            txt = qout.read_text()
            self.assertIn("1.8897261E+00", txt)


class TestAmberFrcmodNonOverwrite(unittest.TestCase):
    def test_filtered_frcmod_preserves_canonical_ff14sb_prmtop(self):
        tleap = shutil.which("tleap") or str(pathlib.Path(sys.executable).with_name("tleap"))
        if not pathlib.Path(tleap).exists():
            self.skipTest("tleap not available")
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            prepin = td / "3YM_amber.prepin"
            frcmod = td / "3YM_amber.frcmod"
            shutil.copy2(REPO / "params/ncaa/3YM/3YM_amber.prepin", prepin)
            faf.regenerate_and_filter(prepin, frcmod)

            def _build(extra: str, name: str) -> str:
                inp = td / f"{name}.in"
                prm = td / f"{name}.prmtop"
                crd = td / f"{name}.inpcrd"
                inp.write_text(
                    f"source leaprc.protein.ff14SB\n{extra}\n"
                    f"m = sequence {{ ACE ALA ALA NME }}\n"
                    f"saveamberparm m {prm} {crd}\nquit\n"
                )
                subprocess.run([tleap, "-f", str(inp)], capture_output=True, text=True, check=True)
                return "\n".join(l for l in prm.read_text().splitlines() if not l.startswith("%VERSION"))

            self.assertEqual(_build("", "base"), _build(f"loadamberparams {frcmod}", "filtered"))


class TestMultiFamilyPyRosettaIntegration(unittest.TestCase):
    def test_five_diverse_ncaa_families_end_to_end(self):
        try:
            paper_repo = ncaa.find_paper_repo(None)
            rosetta_src = ncaa.find_rosetta_source(None)
        except FileNotFoundError:
            self.skipTest("paper_repo or rosetta_source unavailable in this environment")
        if rosetta_src is None:
            self.skipTest("rosetta_source unavailable")

        # Note: includes aromatic ether (L & D), cationic +1, saturated ring, and sidechain N-methylamide!
        families = [
            ("X3L", "N[C@@H](Cc1ccc(O)c(OC)c1)C(=O)O", "L", 0, True),
            ("X3D", "N[C@H](Cc1ccc(O)c(OC)c1)C(=O)O", "D", 0, True),
            ("XKS", "N[C@@H](CCCC[NH3+])C(=O)O", "L", 1, False),
            ("XCH", "N[C@@H](CC1CCCCC1)C(=O)O", "L", 0, False),
            ("XAM", "N[C@@H](CC(=O)NC)C(=O)O", "L", 0, False),
        ]
        with tempfile.TemporaryDirectory(prefix="ncaa_reg_") as td:
            td = pathlib.Path(td)
            for tag, smi, chir, exp_chg, exp_arom in families:
                with self.subTest(tag=tag):
                    cfg = ncaa.Config(
                        name=tag,
                        input=smi,
                        workdir=td / tag,
                        paper_repo=paper_repo,
                        rosetta_source=rosetta_src,
                        chirality=chir,
                        n_confs=4,
                        n_resp=3,
                    )
                    pipe = ncaa.Pipeline(cfg)
                    pipe.stage_preflight()
                    self.assertEqual(pipe._effective_charge(), exp_chg)
                    pipe.stage_prototype()
                    pipe.stage_conformers()

                    # Verify XAM preserved its sidechain N-methylamide (not cleaved!)
                    if tag == "XAM":
                        prm_txt = pipe.params.read_text()
                        n_count = sum(1 for l in prm_txt.splitlines() if l.startswith("ATOM ") and l.split()[1].startswith("N"))
                        self.assertGreaterEqual(n_count, 2, "Sidechain amide N was cleaved!")

                    pyr = pipe._run_pyrosetta_integration_check(chir, exp_arom)
                    self.assertTrue(pyr.get("rosetta_loads"), f"{tag} failed PyRosetta load: {pyr}")
                    self.assertTrue(pyr.get("rosetta_integration_ok"), f"{tag} issues: {pyr}")
                    self.assertTrue(pyr.get("rosetta_has_rotlib"), f"{tag} missing rotlib!")
                    self.assertEqual(pyr["linear_pose_chirality_3d"]["chirality"], chir)
                    self.assertEqual(pyr["rosetta_is_aromatic"], exp_arom)


class TestStreamlitAndCLI(unittest.TestCase):
    def test_app_py_compiles_cleanly(self):
        py_compile.compile(str(REPO / "app.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "rdkit_ncaa_builder.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "run_peptide_bench.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "run_docking_flexpepdock.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "run_flexpepdock.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "run_complex_md.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "compute_server.py"), doraise=True)
        py_compile.compile(str(SCRIPTS / "remote_client.py"), doraise=True)

    def test_cli_run_subcommand_preflight(self):
        r = subprocess.run(
            [
                sys.executable, str(SCRIPTS / "ncaa_pipeline.py"),
                "run", "--stage", "preflight",
                "--name", "XIP", "--input", "N[C@@H](Cc1ccc(I)cc1)C(=O)O",
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("def2-SVP", r.stdout)


class TestRDKitLiveBuilder(unittest.TestCase):
    def test_diverse_ncaa_ensemble_and_zip(self):
        import io
        import zipfile
        import rdkit_ncaa_builder as rnb

        cases = [
            ("X3L", "COC1=CC=CC(C[C@@H](N)C(=O)O)=C1", "L", 0, [], "MMFF94s"),
            ("X3D", "COC1=CC=CC(C[C@H](N)C(=O)O)=C1", "D", 0, [], "MMFF94s"),
            ("XKP", "[NH3+]CCCC[C@@H](N)C(=O)O", "L", 1, [], "MMFF94s"),
            ("XGL", "O=C([O-])CC[C@@H](N)C(=O)O", "L", -1, [], "MMFF94s"),
            ("XBR", "OB(O)c1ccc(C[C@@H](N)C(=O)O)cc1", "L", 0, [], "UFF"),
            ("XBC", "CC(C)(C)OC(=O)N[C@@H](C)C(=O)O", "L", 0, ["boc"], "MMFF94s"),
            ("XLC", "N[C@@H](CS)C(=O)O", "L", 0, [], "MMFF94s"),
            ("XZW", "[NH3+][C@@H](Cc1ccccc1)C(=O)[O-]", "L", 0, [], "MMFF94s"),
        ]
        for tag, smi, chir, exp_chg, pgs, exp_ff in cases:
            with self.subTest(tag=tag):
                res = rnb.build_capped_ensemble_rdkit(
                    smiles=smi, res_name=tag, chirality=chir,
                    protecting_groups=pgs, n_confs=4, embed_attempts=40, seed=42,
                )
                self.assertEqual(res["force_field"], exp_ff)
                self.assertEqual(res["formal_charge"], exp_chg)
                self.assertEqual(res["chirality_3d"]["chirality"], chir)
                self.assertTrue(104.0 <= res["angle_N_CA_C"] <= 118.0)
                self.assertGreaterEqual(res["n_conformers"], 1)
                self.assertEqual(len(res["conformer_sdfs"]), res["n_conformers"])
                with zipfile.ZipFile(io.BytesIO(res["zip_bytes"]), "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn(f"{tag}.min.sdf", names)
                    self.assertIn(f"{tag}_rotamers.pdb", names)
                    self.assertIn("qm_inputs/conf0001.xyz", names)


class TestPeptideBench(unittest.TestCase):
    def test_parse_sequence_spec(self):
        import run_peptide_bench as rpb
        self.assertEqual(rpb.parse_sequence_spec("ALA-GLY-X01-GLY-ALA", "X01"), ("AGAGA", [3]))
        self.assertEqual(rpb.parse_sequence_spec("cyclo(ALA-X01-GLY-X01-ALA)", "X01"), ("AAGAA", [2, 4]))
        self.assertEqual(rpb.parse_sequence_spec("AAXAA", "X01"), ("AAAAA", [3]))
        self.assertEqual(rpb.parse_sequence_spec("AAAAA", "X01", ncaa_index=2), ("AAAAA", [2]))

    def test_linear_and_cyclic_pyrosetta_bench(self):
        import importlib.util
        import json
        if importlib.util.find_spec("pyrosetta") is None:
            self.skipTest("PyRosetta unavailable in this interpreter")
        params_p = REPO / "params" / "ncaa" / "3YM" / "3YM.params"
        if not params_p.exists():
            self.skipTest("3YM fixture params missing")

        with tempfile.TemporaryDirectory(prefix="ncaa_bench_test_") as td:
            td_path = pathlib.Path(td)
            # 1. Linear mode
            lin_out = td_path / "linear"
            r_lin = subprocess.run(
                [
                    sys.executable, str(SCRIPTS / "run_peptide_bench.py"),
                    "--params", str(params_p),
                    "--tag", "3YM",
                    "--mode", "linear",
                    "--sequence", "ALA-ALA-3YM-ALA-ALA",
                    "--n-samples", "2",
                    "--relax-repeats", "1",
                    "--out-dir", str(lin_out),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(r_lin.returncode, 0, r_lin.stdout + r_lin.stderr)
            res_lin = json.loads((lin_out / "bench_result.json").read_text())
            self.assertTrue(res_lin["ok"])
            self.assertTrue(res_lin["pdb_roundtrip_ok"])
            self.assertTrue((lin_out / "best_pose.pdb").is_file())

            # 2. Head-to-tail cyclic mode + AMBER tleap + OpenMM GBn2 check
            cyc_out = td_path / "cyclic"
            prepin_p = REPO / "params" / "ncaa" / "3YM" / "3YM_amber.prepin"
            frcmod_p = REPO / "params" / "ncaa" / "3YM" / "3YM_amber.frcmod"
            cyc_cmd = [
                sys.executable, str(SCRIPTS / "run_peptide_bench.py"),
                "--params", str(params_p),
                "--tag", "3YM",
                "--mode", "cyclic",
                "--sequence", "ALA-GLY-3YM-HIS-ALA",
                "--n-samples", "2",
                "--relax-repeats", "1",
                "--out-dir", str(cyc_out),
            ]
            if prepin_p.is_file() and frcmod_p.is_file():
                cyc_cmd += ["--prepin", str(prepin_p), "--frcmod", str(frcmod_p), "--run-amber", "--md-ps", "1"]
            r_cyc = subprocess.run(cyc_cmd, capture_output=True, text=True)
            self.assertEqual(r_cyc.returncode, 0, r_cyc.stdout + r_cyc.stderr)
            res_cyc = json.loads((cyc_out / "bench_result.json").read_text())
            self.assertTrue(res_cyc["ok"])
            self.assertTrue(res_cyc["pdb_roundtrip_ok"])
            self.assertIsNotNone(res_cyc["cyclic_bond_C_N_A"])
            self.assertTrue(
                1.20 <= res_cyc["cyclic_bond_C_N_A"] <= 1.50,
                f"Cyclic C-N bond failed to close: {res_cyc['cyclic_bond_C_N_A']} A",
            )
            if prepin_p.is_file() and frcmod_p.is_file() and res_cyc.get("amber_openmm", {}).get("ran"):
                self.assertTrue(res_cyc["amber_openmm"]["tleap_ok"], res_cyc["amber_openmm"])
                self.assertTrue(res_cyc["amber_openmm"]["openmm_ok"], res_cyc["amber_openmm"])


class TestRemoteSplitWorker(unittest.TestCase):
    def test_auth_pipeline_and_cyclic_bench_over_http(self):
        import importlib.util
        import io
        import threading
        import time
        import zipfile
        import compute_server as cs
        import remote_client as rc

        with tempfile.TemporaryDirectory(prefix="ncaa_worker_test_") as td:
            httpd, tok, _caps = cs.create_server(
                host="127.0.0.1",
                port=0,
                jobs_root=pathlib.Path(td),
                allow_publish=False,
            )
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                # 1. Wrong token rejected (403)
                bad_client = rc.RemoteWorkerClient(base_url, "wrong-token")
                with self.assertRaises(rc.RemoteWorkerError) as ctx:
                    bad_client.capabilities()
                self.assertIn("403", str(ctx.exception))

                # 2. Valid token connects and reports capabilities
                client = rc.RemoteWorkerClient(base_url, tok)
                caps = client.capabilities()
                self.assertTrue(caps["can_rdkit"])
                self.assertFalse(caps["allow_publish"])

                # 3. Security gates: invalid tag & disabled publish blocked (400)
                with self.assertRaises(rc.RemoteWorkerError) as ctx2:
                    client.submit_pipeline({"name": "../X", "smiles": "CC(N)C(=O)O", "stages": ["preflight"]})
                self.assertIn("400", str(ctx2.exception))
                with self.assertRaises(rc.RemoteWorkerError) as ctx3:
                    client.submit_pipeline({"name": "XIP", "smiles": "N[C@@H](Cc1ccc(I)cc1)C(=O)O", "stages": ["publish"]})
                self.assertIn("400", str(ctx3.exception))

                # 4. Remote pipeline preflight job completes cleanly over HTTP
                sub = client.submit_pipeline({
                    "name": "XIP",
                    "smiles": "N[C@@H](Cc1ccc(I)cc1)C(=O)O",
                    "chirality": "L",
                    "stages": ["preflight"],
                })
                jid = sub["job_id"]
                info = None
                for _ in range(60):
                    info = client.get_job(jid)
                    if info["status"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.2)
                self.assertIsNotNone(info)
                self.assertEqual(info["status"], "completed", info)
                self.assertIn("def2-SVP", info["log_tail"])

                # 5. Remote PyRosetta cyclic bench job over HTTP (if PyRosetta available)
                if importlib.util.find_spec("pyrosetta") is not None and "3YM" in caps.get("published_tags", []):
                    bsub = client.submit_bench({
                        "tag": "3YM",
                        "published_tag": "3YM",
                        "mode": "cyclic",
                        "sequence": "ALA-GLY-3YM-GLY-ALA",
                        "n_samples": 2,
                        "relax_repeats": 1,
                    })
                    bjid = bsub["job_id"]
                    binfo = None
                    for _ in range(120):
                        binfo = client.get_job(bjid)
                        if binfo["status"] in ("completed", "failed", "cancelled"):
                            break
                        time.sleep(0.25)
                    self.assertIsNotNone(binfo)
                    self.assertEqual(binfo["status"], "completed", binfo)
                    bres = binfo["result"]["bench_result"]
                    self.assertTrue(bres["ok"])
                    self.assertTrue(bres["pdb_roundtrip_ok"])
                    self.assertTrue(1.20 <= bres["cyclic_bond_C_N_A"] <= 1.50)
                    self.assertIn("ATOM", binfo["result"]["best_pdb_text"])
                    zbytes = client.download_bundle_zip(bjid)
                    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                        self.assertIn("bench_result.json", set(zf.namelist()))
                        self.assertIn("best_pose.pdb", set(zf.namelist()))

                    # 6. Step 3 Rigid-Body Docking -> Step 4 FlexPepDock -> Step 5 Complex OpenMM MD chained over HTTP
                    dsub = client.submit_dock({
                        "demo_receptor": True,
                        "tag": "3YM",
                        "published_tag": "3YM",
                        "peptide_source_job_id": bjid,
                        "peptide_topology": "cyclic",
                        "dock_mode": "site",
                        "site_residues": "8,12,26",
                        "site_radius": 8.0,
                        "n_decoys": 1,
                        "run_flexpepdock": False,
                    })
                    djid = dsub["job_id"]
                    dinfo = None
                    for _ in range(180):
                        dinfo = client.get_job(djid)
                        if dinfo["status"] in ("completed", "failed", "cancelled"):
                            break
                        time.sleep(0.25)
                    self.assertIsNotNone(dinfo)
                    self.assertEqual(dinfo["status"], "completed", dinfo)
                    dres = dinfo["result"]["dock_result"]
                    self.assertTrue(dres["ok"])
                    self.assertEqual([r["pdb_num"] for r in dres["resolved_site_residues"]], [8, 12, 26])
                    self.assertIn("SiteConstraint CA 8A P", dres.get("site_constraints_cst") or "")
                    self.assertTrue(dres["best_in_pocket"], dres)
                    self.assertLessEqual(dres["best_min_site_ca_dist_A"], 9.5)
                    self.assertTrue(1.20 <= dres["best_cyclic_bond_C_N_A"] <= 1.50)
                    self.assertIn("CONECT", dinfo["result"]["best_complex_pdb_text"])

                    # 7. Step 4 Dedicated FlexPepDock Refinement
                    fsub = client.submit_flexpepdock({
                        "dock_job_id": djid,
                        "tag": "3YM",
                        "published_tag": "3YM",
                        "peptide_chain": dres["peptide_chain"],
                        "peptide_topology": "cyclic",
                        "n_struct": 1,
                        "rb_rot_size": 3.0,
                        "rb_trans_size": 0.5,
                    })
                    fjid = fsub["job_id"]
                    finfo = None
                    for _ in range(180):
                        finfo = client.get_job(fjid)
                        if finfo["status"] in ("completed", "failed", "cancelled"):
                            break
                        time.sleep(0.25)
                    self.assertIsNotNone(finfo)
                    self.assertEqual(finfo["status"], "completed", finfo)
                    fres = finfo["result"]["fpd_result"]
                    self.assertTrue(fres["ok"])
                    self.assertTrue(fres["best_cyclic_closure"]["ring_closed_ok"])

                    if caps.get("can_amber_md"):
                        msub = client.submit_complex_md({
                            "fpd_job_id": fjid,
                            "tag": "3YM",
                            "published_tag": "3YM",
                            "peptide_chain": fres["peptide_chain"],
                            "peptide_topology": "cyclic",
                            "solvent_model": "explicit_tip3p",
                            "box_pad_a": 8.0,
                            "ionic_strength_m": 0.15,
                            "md_ps": 1.0,
                        })
                        mjid = msub["job_id"]
                        minfo = None
                        for _ in range(240):
                            minfo = client.get_job(mjid)
                            if minfo["status"] in ("completed", "failed", "cancelled"):
                                break
                            time.sleep(0.25)
                        self.assertIsNotNone(minfo)
                        self.assertEqual(minfo["status"], "completed", minfo)
                        mres = minfo["result"]["complex_md_result"]
                        self.assertTrue(mres["tleap_ok"], mres)
                        self.assertTrue(mres["openmm_ok"], mres)
                        self.assertEqual(mres["solvent_model"], "explicit_tip3p")
                        self.assertGreater(mres["n_waters"], 100)
                        self.assertIn("CONECT", minfo["result"]["final_pdb_text"])
                        self.assertIn("MonteCarloBarostat", minfo["result"]["standalone_script_text"])
            finally:
                httpd.shutdown()
                httpd.server_close()


class TestWholePeptideParserAndNotebooks(unittest.TestCase):
    def test_cyclic_published_3ym_auto_match(self):
        import peptide_smiles_parser as psp

        smi = "COc1cc(C[C@H]2NC(=O)CNC(=O)[C@H](C)NC(=O)[C@@H]3CCCN3C(=O)[C@H](CC(N)=O)NC2=O)ccc1O"
        dec = psp.decompose_peptide_smiles(smi)
        self.assertTrue(dec["ok"])
        self.assertEqual(dec["topology"], "cyclic")
        self.assertEqual(dec["n_residues"], 5)
        self.assertEqual([r["tag"] for r in dec["reused_published_ncaas"]], ["3YM"])
        self.assertEqual(dec["unique_novel_ncaas"], [])
        self.assertEqual(dec["covalent_blocks"], [])

    def test_multi_ncaa_deduplication_and_chirality(self):
        import peptide_smiles_parser as psp

        smi = (
            "C[C@@H]1NC(=O)[C@@H]2CCCN2C(=O)[C@@H](Cc2ccc3ccccc3c2)NC(=O)"
            "[C@H](Cc2ccc(I)cc2)NC(=O)[C@H](CC(C)C)NC(=O)[C@H](Cc2ccc(I)cc2)NC1=O"
        )
        dec = psp.decompose_peptide_smiles(smi)
        self.assertTrue(dec["ok"])
        self.assertEqual(dec["topology"], "cyclic")
        self.assertEqual(dec["n_residues"], 6)
        novels = dec["unique_novel_ncaas"]
        self.assertEqual(len(novels), 2)
        tags = {n["tag"]: n for n in novels}
        # One repeated L-4-IodPhe (auto def2-SVP) + one D-NaphthylAla
        iod = next(n for n in novels if len(n["positions"]) == 2)
        nap = next(n for n in novels if len(n["positions"]) == 1)
        self.assertEqual(iod["chirality"], "L")
        self.assertEqual(iod["preflight"]["opt_basis"], "def2-SVP")
        self.assertEqual(nap["chirality"], "D")

    def test_disulfide_covalent_crosslink_block_detection(self):
        import peptide_smiles_parser as psp

        smi = "N[C@@H]1CSSC[C@H](C(=O)O)NC(=O)CNC(=O)[C@H](C)NC1=O"
        dec = psp.decompose_peptide_smiles(smi)
        self.assertTrue(dec["ok"])
        self.assertEqual(dec["topology"], "cyclic_crosslinked")
        self.assertEqual(len(dec["covalent_blocks"]), 1)
        self.assertEqual(dec["covalent_blocks"][0]["bridge_type"], "disulfide_bridge")

    def test_parse_multi_ncaa_sequence(self):
        import run_peptide_bench as rpb

        one_letter, muts = rpb.parse_multi_ncaa_sequence("ALA-X01-DPRO-X02-GLY", {"X01", "X02"})
        self.assertEqual(one_letter, "AAAAG")
        self.assertEqual(muts, [(2, "X01"), (3, "DPRO"), (4, "X02")])

    def test_five_numbered_notebooks_valid_json_and_python(self):
        import ast
        import json
        from pathlib import Path

        nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
        expected = [
            "01_step1_parameterize_ncaa.ipynb",
            "02_step2_build_close_peptide.ipynb",
            "03_step3_rigid_body_docking.ipynb",
            "04_step4_flexpepdock_refinement.ipynb",
            "05_step5_explicit_tip3p_openmm_md.ipynb",
        ]
        for fname in expected:
            p = nb_dir / fname
            self.assertTrue(p.is_file(), f"Missing notebook {fname}")
            nb = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            md_text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
            self.assertIn("Literature", md_text)
            for c in nb["cells"]:
                if c["cell_type"] == "code":
                    ast.parse("".join(c["source"]))

    def test_rename_params_handles_rosetta_pdb_truncated_halogen_name(self):
        """Regression test: molfile_to_params_polymer writes CLT1 in .params but truncated CLT in _0001.pdb."""
        import tempfile
        from pathlib import Path
        import rename_rosetta_params_atoms as rpa

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            params_p = tdp / "XCL.params"
            pdb_p = tdp / "XCL_0001.pdb"
            sdf_p = tdp / "XCL.min.poly.sdf"
            params_p.write_text(
                "NAME XCL\n"
                "ATOM  N   Nbb  NH1  -0.47\n"
                "ATOM CLT1 Cl   CL   -0.13\n"
                "BOND_TYPE  N   CLT1 1\n",
                encoding="utf-8",
            )
            pdb_p.write_text(
                "HETATM    1  N   XCL X   1       0.000   0.000   0.000  1.00 20.00           N  \n"
                "HETATM    2  CLT XCL X   1       1.700   0.000   0.000  1.00 20.00          CL  \n",
                encoding="utf-8",
            )
            sdf_p.write_text(
                "\n     RDKit          3D\n\n"
                "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
                "    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n"
                "    1.7000    0.0000    0.0000 Cl  0  0  0  0  0  0  0  0  0  0  0  0\n"
                "  1  2  1  0\n"
                "M  END\n"
                ">  <PDBAtomNames>  (1)\n"
                "N,Cl1\n\n$$$$\n",
                encoding="utf-8",
            )
            mapping = rpa.derive_mapping(str(pdb_p), str(sdf_p), 0.05, params_path=str(params_p))
            self.assertEqual(mapping, {"CLT1": "Cl1"})
            rpa.rewrite_params(str(params_p), mapping)
            rewritten = params_p.read_text(encoding="utf-8")
            self.assertIn("ATOM  Cl1 Cl   CL", rewritten)
            self.assertIn("BOND_TYPE N Cl1 1", rewritten)

    def test_psi4_esp_and_opt_normalize_uppercase_two_letter_elements(self):
        """Regression test: Psi4 save_string_xyz outputs CL/BR/SE/SI uppercase; VDW & COV lookups must normalize."""
        import importlib
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest.mock import patch

        with patch.dict(sys.modules, {"psi4": types.SimpleNamespace()}):
            psi4_opt = importlib.import_module("psi4_opt")
            psi4_esp = importlib.import_module("psi4_esp")
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "cl.xyz"
                p.write_text("3\ntest\nC 0.0 0.0 0.0\nCL 1.75 0.0 0.0\nBR -1.90 0.0 0.0\n", encoding="utf-8")
                atoms_opt, coords_opt = psi4_opt.read_xyz(str(p))
                self.assertEqual(atoms_opt, ["C", "Cl", "Br"])
                self.assertEqual(psi4_opt.infer_bond_set(atoms_opt, coords_opt), {(0, 1), (0, 2)})

                atoms_esp, _ = psi4_esp.read_xyz(str(p))
                self.assertEqual(atoms_esp, ["C", "Cl", "Br"])
                radii = psi4_esp._lookup_vdw(["C", "CL", "BR", "SE", "SI", "I"])
                self.assertEqual(len(radii), 6)

    def test_blk_token_gives_clear_error_and_d_aa_passes_dock_validation(self):
        import tempfile
        from pathlib import Path
        import run_peptide_bench as rpb
        import run_docking_flexpepdock as rdf

        with self.assertRaises(ValueError) as ctx:
            rpb.parse_multi_ncaa_sequence("BLK1-LEU-ALA-DSER-X01-BLK1", {"X01"})
        self.assertIn("covalent-crosslink placeholder", str(ctx.exception))

        one_l, muts = rpb.parse_multi_ncaa_sequence("LEU-ALA-DSE-PRO-X01", {"X01"})
        self.assertEqual(one_l, "LAAPA")
        self.assertEqual(muts, [(3, "DSER"), (5, "X01")])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dser_x01.pdb"
            p.write_text(
                "ATOM      1  CA  DSE P   4       0.000   0.000   0.000  1.00 20.00           C\n"
                "ATOM      2  CA  X01 P   6       3.800   0.000   0.000  1.00 20.00           C\n",
                encoding="utf-8",
            )
            # DSE is built-in Rosetta D-Serine and must NOT trigger a tag-mismatch error
            rdf.validate_pdb_ncaa_tags(p, {"X01"})

    def test_tetrazole_linker_macrocycle_preserves_all_80_heavy_atoms_and_detects_non_alpha_linker(self):
        import peptide_smiles_parser as psp
        import preflight

        # Public non-proprietary 9-monomer cyclic peptide with a literature-grounded
        # 1,5-disubstituted tetrazole cis-amide mimic backbone linker
        # (Zabrocki et al., J. Am. Chem. Soc. 1988, 110:5875-5880):
        # cyclo(Nle - TetrazoleLinker - GLY - GLY - VAL - TYR - DPRO - TRP - 4FPhe)
        smi = (
            "CCCC[C@@H]1NC(=O)[C@H](Cc2ccc(F)cc2)NC(=O)[C@H](Cc2c[nH]c3ccccc23)NC(=O)"
            "[C@H]2CCCN2C(=O)[C@H](Cc2ccc(O)cc2)NC(=O)[C@H](C(C)C)NC(=O)CNC(=O)CNC(=O)"
            "CCn2nnnc2CCNC1=O"
        )
        dec = psp.decompose_peptide_smiles(smi)
        self.assertTrue(dec["ok"])
        self.assertEqual(dec["topology"], "cyclic")
        self.assertEqual(dec["n_residues"], 9)
        self.assertEqual(dec["covalent_blocks"], [])
        # Exact atom-for-atom conservation: all 80 heavy atoms accounted for!
        total_heavy = sum(len(r["orig_atom_indices"]) for r in dec["residues"])
        self.assertEqual(total_heavy, 80)
        # Ring rotated so both pos 1 and pos 9 are α-AAs (non-α tetrazole linker interior)
        self.assertFalse(dec["residues"][0]["is_non_alpha_linker"])
        self.assertFalse(dec["residues"][-1]["is_non_alpha_linker"])
        novels = dec["unique_novel_ncaas"]
        self.assertEqual(len(novels), 3)
        linkers = [n for n in novels if n.get("is_non_alpha_linker")]
        self.assertEqual(len(linkers), 1)
        self.assertTrue(linkers[0]["preflight_ok"])
        self.assertEqual(linkers[0]["scaffold_class"], "NON_ALPHA_LINKER")
        self.assertIn("nnnn", linkers[0]["smiles"])

        pf = preflight.run_preflight(raw_input=linkers[0]["smiles"], name="X02", chirality="detect")
        self.assertTrue(pf.ok)
        self.assertEqual(pf.scaffold["scaffold_class"], "NON_ALPHA_LINKER")


if __name__ == "__main__":
    unittest.main()
