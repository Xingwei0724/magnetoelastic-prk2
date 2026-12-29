"""Regression tests for the serial experiment. No MPI or FEM solver is started."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def load_driver():
    from importlib import import_module
    folder = Path(__file__).resolve().parents[1] / "experiments/02_magnetic_solvers"
    with patch.dict(sys.modules), patch.object(sys, "path", [str(folder), *sys.path]):
        for name in ("driver", "benchmark"):
            sys.modules.pop(name, None)
        return import_module("driver"), import_module("benchmark")


driver, bench = load_driver()
ARCHIVE = driver.load(driver.REFERENCE)


class MagneticChecks(unittest.TestCase):
    def test_invalid_statistics(self):
        for backend, status, target, value in (
            ("direct", "completed", "factor_seconds", -0.1),
            ("ilu", "completed", "gmres_seconds", 1e8),
            ("none", "completed", "factor_seconds", 0.01),
            ("none", "completed", "krylov_iterations", 4.2),
            ("ilu", "completed", "krylov_iterations", 601),
            ("none", "stopped", "total_iterations", 10021),
            ("none", "stopped", "ksp_setup_seconds", 1e8),
            ("none", "stopped", "gmres_seconds", float("nan")),
            ("none", "stopped", "reason", "DIVERGED_ITS"),
        ):
            with self.subTest(backend=backend, target=target):
                rows = copy.deepcopy(ARCHIVE)
                row = next(r for r in rows if r["solver"] == backend and r["status"] == status)
                stats = row["stop"] if status == "stopped" else row["stages"][0]
                stats[target] = value
                with self.assertRaises(ValueError):
                    driver.check_records(rows, False, ARCHIVE)

    def test_platform_changes_are_reported(self):
        rows = copy.deepcopy(ARCHIVE)
        trial = next(r for r in rows if r["solver"] == "ilu")
        trial["solve_seconds"] *= 2
        trial["stages"][0]["krylov_iterations"] += 1
        report = driver.check_records(rows, False, ARCHIVE)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(len(report["iteration_changes"]), 1)

    def test_resume_worker_groups(self):
        direct = (8, "6N", "direct", 1)
        batch = [(32, "6N", "ilu", 1), (32, "3N", "ilu", 1)]
        plan = [("A-warmup", [(4, "6N", "direct", 1)]), ("A", [direct]), ("ILU-1", batch)]
        source = {driver.identity(r): r for r in ARCHIVE}
        calls = []

        def mock_worker(cmd, check):
            cases = list(map(tuple, json.loads(cmd[-2])))
            calls.append(cases)
            if cases[0][0] == 4:
                rows = [dict(n=4, method="6N", solver="direct", repeat=1, status="completed")]
            else:
                rows = [copy.deepcopy(source[case]) for case in cases]
                for r in rows:
                    r["energy"] = source[r["n"], "6N", "direct", 1]["energy"]
                if cases == [direct]:
                    np.savez(Path(cmd[-3]) / "reference_n8.npz",
                             fields=np.ones((9**3, 201)), energy=rows[0]["energy"])
            Path(cmd[-1]).write_text(json.dumps(dict(pid=21, cpu=0, rows=rows)), encoding="utf-8")

        def validate(rows):
            driver.check_records(rows, False, ARCHIVE, partial=True, computed=True)

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "schedule", return_value=plan), \
                patch.object(driver, "schedule", return_value=plan), \
                patch.object(sys, "platform", "linux"), patch("shutil.which", return_value="mpiexec"), \
                patch.object(os, "sched_getaffinity", return_value={0}, create=True), \
                patch.object(subprocess, "run", side_effect=mock_worker):
            folder = Path(tmp)
            bench.compute(folder, validate=validate)
            saved = driver.load(folder)
            driver.check_launches(folder, saved, False)
            # An interrupted group cannot contribute just its first measurement.
            (folder / "records.json").write_text(json.dumps(saved[:-1]), encoding="utf-8")
            calls.clear()
            bench.compute(folder, validate=validate, resume=True)
            self.assertEqual(calls, [plan[0][1], batch])
            self.assertEqual(driver.load(folder), saved)
            self.assertEqual(driver.load(next(folder.glob("before-resume-*"))), saved[:-1])
            # A changed NPZ must invalidate the reference worker and all followers.
            with (folder / "reference_n8.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(ValueError):
                driver.check_launches(folder, saved, False)
            calls.clear()
            bench.compute(folder, validate=validate, resume=True)
            self.assertEqual(calls, [cases for _, cases in plan])
            driver.check_launches(folder, driver.load(folder), False)


if __name__ == "__main__":
    unittest.main()
