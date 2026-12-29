"""Regression checks for experiment discovery and interrupted runs."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
run_unit = runpy.run_path(str(ROOT / "src/run_checkpoint.py"))["run_unit"]


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "new copy"
        self.root.mkdir()
        shutil.copyfile(ROOT / "run.py", self.root / "run.py")
        shutil.copyfile(ROOT / "reference_sha256.json", self.root / "reference_sha256.json")
        shutil.copytree(ROOT / "reference_data/01", self.root / "reference_data/01")
        shutil.copytree(ROOT / "experiments/01_convergence", self.root / "experiments/01_convergence")

    def call(self, *args, success=True):
        p = subprocess.run([sys.executable, "-B", str(self.root / "run.py"), *args],
                           cwd=self.root, capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def test_missing_and_duplicate_groups(self):
        msg = self.call("verify", "--all", "--reference", success=False)
        self.assertIn("one experiment directory", msg)
        (self.root / "experiments/01_duplicate").mkdir()
        msg = self.call("verify", "--experiment", "01", "--reference", success=False)
        self.assertIn("Duplicate experiment", msg)

    def test_latest_plan_must_have_reached_group(self):
        runs = self.root / "results"
        first = runs / "full-1/01"
        shutil.copytree(self.root / "reference_data/01", first / "data")
        (first / "state.json").write_text(json.dumps(dict(status="pass", experiment="01", action="full")))
        (runs / "full-2").mkdir()
        (runs / "full-2/plan.json").write_text(json.dumps(dict(experiments=["01"])))
        self.assertIn("did not reach", self.call("verify", "--experiment", "01", success=False))
        self.call("verify", "--experiment", "01", "--run-id", "full-1")

    def test_reuse_and_repair(self):
        previous = self.root / "old"
        previous.mkdir()
        def run(data):
            def compute():
                (data / "samples").mkdir(parents=True)
                (data / "samples/field").write_bytes(b"computed")
            return run_unit(data, "case1", ["samples"], compute)
        with patch.dict(os.environ, {"REPRO_PREVIOUS": ""}):
            run(previous)
        with patch.dict(os.environ, {"REPRO_PREVIOUS": str(previous)}):
            new = self.root / "new"
            run_unit(new, "case1", ["samples"], lambda: self.fail("valid unit recomputed"))
            (previous / "samples/field").write_bytes(b"bad")
            repaired = self.root / "repaired"
            run(repaired)
            self.assertEqual((previous / "samples/field").read_bytes(), b"bad")
            self.assertEqual((new / "samples/field").read_bytes(), b"computed")
            self.assertEqual((repaired / "samples/field").read_bytes(), b"computed")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux launcher lock")
    def test_full_resume_cli(self):
        # An intentionally interrupted synthetic worker tests only the launcher protocol.
        driver = self.root / "experiments/01_convergence/driver.py"
        driver.write_text(
            "from pathlib import Path\nimport os, sys\n"
            "data = Path(sys.argv[2])\n"
            "if 'REPRO_PREVIOUS' not in os.environ:\n"
            "    (data / 'partial').write_text('first')\n"
            "    sys.exit(2)\n"
            "assert os.environ['REPRO_RESUME'] == '1'\n"
            "assert (Path(os.environ['REPRO_PREVIOUS']) / 'partial').read_text() == 'first'\n"
            "(data / 'finished').write_text('second')\n", encoding="utf-8")
        opts = ("full", "--experiment", "01")
        self.call(*opts, success=False)
        first, = (self.root / "results").glob("full-*")
        self.call(*opts, "--resume", first.name)
        self.assertEqual((first / "01/data/partial").read_text(), "first")
        self.assertEqual(len(list((self.root / "results").glob("full-*/01/data/finished"))), 1)
        driver.write_text("raise RuntimeError('changed')", encoding="utf-8")
        self.assertIn("code_sha256 changed", self.call(*opts, "--resume", first.name, success=False))


if __name__ == "__main__":
    unittest.main()
