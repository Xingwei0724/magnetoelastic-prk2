"""Section 6.4 tests using archive copies and temporary files, without MPI."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "experiments/04_near_incompressibility"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(HERE), *sys.path]):
        spec.loader.exec_module(module)
    return module


driver = load("driver")
records = load("timing_records")


class TimingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_mechanics(self):
        report = driver.verify(driver.REF, quick=False)
        values = {r["variant"]: round(r["cn_mechanical_median_s"], 1)
                  for r in report["mechanical_timings"]
                  if (r["mesh_n"], r["lam"], r["steps"]) == (16, 10, 40)}
        self.assertEqual(values, {"hu": 29.9, "q2_zero_lift": 29.1})
        data = shutil.copytree(driver.REF, self.root / "copy")
        path = data / "work_precision/n8/lambda1/timings.csv"
        rows = driver.rows(path)
        for key in ("unit_error", "matrix_assemblies", "cn_numeric_count", "cn_backsolve_count"):
            with self.subTest(column=key):
                records.save_rows(path, [{**rows[0], key: 999}, *rows[1:]])
                with self.assertRaises(ValueError):
                    driver.verify(data, quick=False)

    def test_resume_uses_validated_groups(self):
        data = self.root / "run"
        data.mkdir()
        shutil.copyfile(driver.REF / "comparison_n16.txt", data / "comparison_n16.txt")
        src = driver.REF / "work_precision"
        dest = data / "work_precision"
        shutil.copytree(src / "n8", dest / "n8")
        partial = dest / "n16/lambda1"
        partial.mkdir(parents=True)
        (partial / "metadata.json").write_text("{}", encoding="utf-8")
        with patch.object(driver, "execute") as launch:
            driver.calculate(data, quick=False, resume=True)
            self.assertEqual(launch.call_count, 2)
            self.assertIn("--resume", launch.call_args_list[0].args)
            self.assertNotIn("--resume", launch.call_args_list[1].args)
        (dest / "n8/lambda1/summary.csv").write_text("", encoding="utf-8")
        with patch.object(driver, "execute") as launch, self.assertRaises(ValueError):
            driver.calculate(data, quick=False, resume=True)
        launch.assert_not_called()

    def test_checkpoint_and_interruption(self):
        metadata = {"mesh_n": 8, "lambda": 1}
        (self.root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        source = driver.REF / "work_precision/n8/lambda1/timings.csv"
        path = self.root / "timings.csv"
        lines = source.read_bytes().splitlines(keepends=True)
        partial = lines[0] + lines[1] + lines[2][:20]
        path.write_bytes(partial)
        with self.assertRaises(ValueError):
            records.read_checkpoint(self.root, {**metadata, "lambda": 10})
        good = records.read_checkpoint(self.root, metadata)
        self.assertEqual(len(good), 1)
        self.assertEqual(next(self.root.glob("*.bak")).read_bytes(), partial)
        with self.assertRaises(InterruptedError), records.atomic_output(path) as stream:
            stream.write("interrupted")
            raise InterruptedError
        self.assertEqual(path.read_bytes(), partial)
        records.save_rows(path, [good[0], driver.rows(source)[1]])
        self.assertEqual(len(records.read_checkpoint(self.root, metadata)), 2)
        path.write_bytes(partial + b"\n")
        with self.assertRaises(ValueError):
            records.read_checkpoint(self.root, metadata)

    def test_time_ticks(self):
        with patch.dict(os.environ, MPLCONFIGDIR=str(self.root)):
            plot = load("plot_work_precision")
        for mesh, ticks in ((8, [4, 6, 8, 10, 12]), (16, [50, 70, 100, 150])):
            self.assertEqual(plot.time_ticks(mesh, True, []), ticks)
            for scale in (0.1, 4):
                values = [scale * x for x in ticks]
                actual = plot.time_ticks(mesh, False, values)
                self.assertEqual(len(set(actual)), 4)
                self.assertAlmostEqual(min(actual), min(values))
                self.assertAlmostEqual(max(actual), max(values))
