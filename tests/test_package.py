"""Fast, non-destructive checks. Run python -B -m unittest discover -s tests -v."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MagneticBenchmarkTests(unittest.TestCase):
    def test_published_trials_and_warmups(self):
        import runpy
        old_path = sys.path[:]
        try:
            module = runpy.run_path(str(ROOT / "experiments/02_magnetic_solvers/benchmark.py"))
        finally:
            sys.path[:] = old_path
        records = json.loads((ROOT / "reference_data/02/records.json").read_text(encoding="utf-8"))
        archived = {(r["n"], r["method"], r["solver"], r["repeat"]) for r in records}
        for quick, workers, total in ((True, 16, 12), (False, 57, 60)):
            plan = list(module["schedule"](quick))
            self.assertEqual(len(plan), workers)
            warmups = [cases for group, cases in plan if group.endswith("-warmup")]
            self.assertEqual(len(warmups), 6)
            self.assertTrue(all(len(cases) == 1 and cases[0][0] == 4 for cases in warmups))
            self.assertTrue(all(len(cases) == 1 for group, cases in plan if group in ("A", "C2")))
            self.assertEqual([len(cases) for group, cases in plan if group.startswith("ILU-")],
                             [3, 1] if quick else [3, 6, 3])
            measured = [c for group, cases in plan if not group.endswith("-warmup") for c in cases]
            self.assertEqual(len(measured), total)
            expected = {(4, m, s, 1) for _, m, s, _ in archived} if quick else archived
            self.assertEqual(set(measured), expected)


class PackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "portable copy"
        self.root.mkdir()
        for name in ("run.py", "reference_sha256.json"):
            shutil.copyfile(ROOT / name, self.root / name)
        for folder in ("experiments/01_convergence", "reference_data/01"):
            shutil.copytree(ROOT / folder, self.root / folder)

    def call(self, *args, success=True):
        result = subprocess.run([sys.executable, "-B", str(self.root / "run.py"),
                                 *args, "--experiment", "01"], cwd=self.root.parent,
                                capture_output=True, text=True)
        message = result.stdout + result.stderr
        self.assertEqual(result.returncode == 0, success, message)
        return message

    def test_read_only_archive(self):
        self.call("verify", "--reference")
        self.call("plot")
        self.call("plot")
        paths = list((self.root / "results").glob("plot-*/01/output/table_2.csv"))
        self.assertEqual(len(paths), 2)
        self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
        self.call("verify", "--reference")

    def test_modified_archive_is_rejected(self):
        (self.root / "reference_data/01/cuboid_time.csv").write_text("changed\n", encoding="utf-8")
        self.assertIn("Modified reference file", self.call("verify", "--reference", success=False))

    def test_all_bar_parameters_are_exported(self):
        driver = ROOT / "experiments/05_fecosib_bar"
        command = ("import sys, pathlib; sys.path.insert(0, sys.argv[1]); "
                   "import driver; driver.make_table(pathlib.Path(sys.argv[2]))")
        subprocess.run([sys.executable, "-B", "-c", command, str(driver), str(self.root)],
                       cwd=self.root.parent, check=True)
        with (self.root / "table_6.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(bool(r["derived"]) for r in rows), 8)
        self.assertEqual(float(rows[0]["value"]), 1.25663706e-6)
        self.assertAlmostEqual(float(rows[0]["derived_value"]), 2.83, places=2)

    def test_no_silent_fallback(self):
        self.assertIn("No full run", self.call("verify", success=False))
        self.call("verify", "--run-id", "../reference_data", success=False)

    def test_numerical_mismatch_and_incomplete_run(self):
        # This fixture tests routing and the error comparator, without a solve.
        case = self.root / "results/full-test1/01"
        shutil.copytree(self.root / "reference_data/01", case / "data")
        state = dict(status="pass", action="full", experiment="01")
        (case / "state.json").write_text(json.dumps(state), encoding="utf-8")
        self.call("verify", "--run-id", "full-test1")
        p = case / "data/cuboid_time.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        values = lines[1].split(",")
        values[2] = str(1.1 * float(values[2]))
        lines[1] = ",".join(values)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertIn("relative error", self.call("verify", success=False))
        state["status"] = "fail"
        (case / "state.json").write_text(json.dumps(state), encoding="utf-8")
        self.assertIn("completed full run", self.call("verify", success=False))


if __name__ == "__main__":
    unittest.main()
