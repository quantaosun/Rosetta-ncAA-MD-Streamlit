#!/usr/bin/env python3
"""Tests for the support-all-residue PyRosetta.notebooks workflow."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "ncaa"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import pyrosetta_notebooks_workflow as wf  # noqa: E402


class TestWorkflowHelpers(unittest.TestCase):
    def test_parse_sequence_any_tag(self):
        self.assertEqual(wf.parse_sequence_spec("AAAAA", "QAM", ncaa_index=3), ("AAAAA", [3]))
        self.assertEqual(wf.parse_sequence_spec("ALA-GLY-QAM-GLY-ALA", "QAM"), ("AGAGA", [3]))
        self.assertEqual(wf.parse_sequence_spec("AAXAA", "QAM"), ("AAAAA", [3]))

    def test_params_metadata_no_hardcoded_tag(self):
        params = REPO / "params" / "ncaa" / "3YM" / "3YM.params"
        if not params.is_file():
            self.skipTest("3YM fixture params missing")
        meta = wf.read_params_metadata(params)
        self.assertEqual(wf.read_params_tag(params), "3YM")
        self.assertEqual(meta["expected_chirality"], "L")
        self.assertGreater(meta["natoms"], 0)


class TestWorkflowCLI(unittest.TestCase):
    def test_catalog(self):
        try:
            repo = wf.find_notebooks_repo()
        except FileNotFoundError:
            self.skipTest("PyRosetta.notebooks checkout not available")
        cat = wf.build_catalog(repo)
        self.assertGreater(cat["scanned_notebooks"], 0)
        self.assertIn("notebooks", cat)
        md = wf.catalog_markdown(cat)
        self.assertIn("end-to-end", md.lower())

    def test_workflow_on_published_params(self):
        try:
            import pyrosetta  # noqa: F401
        except Exception:
            self.skipTest("PyRosetta not available in this interpreter")
        params = REPO / "params" / "ncaa" / "3YM" / "3YM.params"
        if not params.is_file():
            self.skipTest("3YM fixture params missing")
        with tempfile.TemporaryDirectory(prefix="ncaa_nb_wf_test_") as td:
            out = pathlib.Path(td) / "wf"
            r = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "pyrosetta_notebooks_workflow.py"),
                    "run",
                    "--params", str(params),
                    "--tag", "3YM",
                    "--sequence", "AAAAA",
                    "--ncaa-index", "3",
                    "--out-dir", str(out),
                    "--with-cyclic",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            res_file = out / "workflow_result.json"
            self.assertTrue(res_file.is_file())
            res = json.loads(res_file.read_text())
            self.assertTrue(res["ok"])
            stage_ids = {s["id"] for s in res["stages"]}
            self.assertIn("01_params_and_pose_basics", stage_ids)
            self.assertIn("05_packing_design_resfile", stage_ids)
            self.assertIn("06_refinement_pdb_roundtrip", stage_ids)
            self.assertIn("07_cyclic_closure", stage_ids)
            roundtrip = next(
                s for s in res["stages"] if s["id"] == "06_refinement_pdb_roundtrip"
            )["details"]["pdb_roundtrip"]
            self.assertTrue(roundtrip.get("ok"))


if __name__ == "__main__":
    unittest.main()
