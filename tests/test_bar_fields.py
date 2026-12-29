"""Exercise the FeCoSiB spatial comparisons without running a finite element solve."""
import runpy
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "experiments/05_fecosib_bar"
with patch.object(sys, "path", [str(HERE), *sys.path]), patch.dict(sys.modules):
    sys.modules.pop("parameters", None)
    bar = runpy.run_path(str(HERE / "verification.py"))
ARCHIVE = bar["REFERENCE"]


class BarFields(unittest.TestCase):
    def test_archive_and_reordered_grid(self):
        fields = bar["verify"](ARCHIVE)["spatial_fields"]
        self.assertEqual(fields["fig7_section_delta_u_pm"]["frames"], 6)
        self.assertEqual(fields["fig9_section_mz"]["shape"], [13, 41])
        self.assertTrue(all("max_abs_error" not in row for row in fields.values()))

        folder = ARCHIVE / "inverse_fields"
        with np.load(folder / "mesh.npz") as f:
            mesh = dict(f)
        with np.load(folder / "case_01/fields/step_0000.npz") as f:
            u, m = f["u_q2"], f["m"]
        original = bar["BarGrid"](folder / "mesh.npz", (40, 12, 12))
        # Change cell and vertex numbering independently of the material coordinates.
        mesh["xyz"] = mesh["xyz"][::-1]
        mesh["q2_xyz"] = mesh["q2_xyz"][::-1]
        mesh["displacement_vertex_keys"] = len(m)-1-mesh["displacement_vertex_keys"][::-1]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mesh.npz"
            np.savez(path, **mesh)
            reordered = bar["BarGrid"](path, (40, 12, 12))
        np.testing.assert_allclose(original.displacement_pm(u), reordered.displacement_pm(u[::-1]),
                                   rtol=0., atol=1e-12)
        np.testing.assert_array_equal(original.order, len(m)-1-reordered.order)

    def test_local_mismatch_with_preserved_averages(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "bar"
            shutil.copytree(ARCHIVE, data)
            result = bar["verify"](data)
            self.assertEqual(result["mode"], "recomputed")
            self.assertTrue(all(x["max_abs_error"] == 0 for x in result["spatial_fields"].values()))
            for folder, case, step, diagnostic in (
                ("inverse_fields", 1, 0, "fig5_vertex_u_pm"),
                ("direct_fields", 1, 125, "fig7_section_delta_u_pm"),
                ("inverse_fields", 3, 500, "fig9_section_mz"),
            ):
                with self.subTest(diagnostic=diagnostic):
                    name = Path(folder) / f"case_{case:02d}/fields/step_{step:04d}.npz"
                    with np.load(ARCHIVE / name) as f:
                        frame = dict(f)
                    if case == 3:
                        # Reflect the midplane except for the x=10 observation line.
                        m = frame["m"].reshape(13, 13, 41, 3)[6]
                        m[:, :20] = m[::-1, :20].copy()
                        m[:, 21:] = m[::-1, 21:].copy()
                    else:
                        # Opposite changes at two distinct points of equal quadrature weight.
                        with np.load(ARCHIVE / folder / "mesh.npz") as mesh:
                            xyz = mesh["q2_xyz"]
                            corner = int(mesh["q2_corner_indices"][0])
                            ids = np.flatnonzero(np.isclose(xyz[:, corner, 1], 3.))[:2]
                        frame["u_q2"][ids, corner, 2] += np.array([1., -1.])*1e-5
                    np.savez(data / name, **frame)
                    try:
                        with self.assertRaisesRegex(AssertionError, diagnostic):
                            bar["verify"](data)
                    finally:
                        shutil.copyfile(ARCHIVE / name, data / name)


if __name__ == "__main__":
    unittest.main()
