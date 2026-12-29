"""Check Figures 10–12 using only NumPy and the exported observables."""
import json
import numpy as np

import check_loading_rate as rate
import check_thin_field
from plot_film_vectors import endpoint

MESH = (16, 6, 2)  # n in x and y, substrate layers, film layers
RATIOS = (.005, .01, .05, .1)
PEAKS = ("peak_mz", "peak_sxx_MPa", "peak_gap_x_MPa")


def close(actual, target, atol, rtol=0.):
    np.testing.assert_allclose(actual, target, atol=atol, rtol=rtol, equal_nan=False)


def table(path):
    a = np.genfromtxt(path, names=True, delimiter="," if path.suffix == ".csv" else "\t")
    if not len(a) or not all(np.isfinite(a[name]).all() for name in a.dtype.names):
        raise ValueError(f"Empty or nonfinite table: {path}")
    return a


def settings(data):
    cfg = json.loads((data / "run.json").read_text(encoding="utf-8"))["settings"]
    for name, expected in (("mesh", MESH), ("dt_ps", 1), ("steps", 800),
                           ("field_ratio", .005), ("ratios", RATIOS), ("hold_ps", 800),
                           ("fields_mT", np.arange(0, 81, 5)), ("rise_ps", rate.FIGURE_RISE_TIMES)):
        np.testing.assert_array_equal(cfg[name], expected)


def constant(data, ref):
    check_thin_field.run(data, MESH)
    comparison = table(data / "stationary_comparison.txt")
    history = table(data / "history.txt")
    static = table(data / "stationary.txt")
    if len(history) != 23*21 or static["static_residual"].max() > 1.e-7:
        raise ArithmeticError("Incomplete trajectories or unconverged equilibrium")
    stress = comparison["stress_rel"].max()
    curvature = comparison["curvature_rel"].max()
    thin = comparison["stoney_rel"][comparison["ratio"] == .005].max()
    if stress >= 1.e-5 or curvature >= 6.e-5 or thin >= .0111:
        raise ArithmeticError(f"Equilibrium or Stoney threshold exceeded: {stress}, {curvature}, {thin}")
    for name in ("field.txt", "thickness.txt"):
        a = table(data / name)
        for col, val in zip(("n", "ns", "nf", "steps", "dt_ps", "t_ps"), (*MESH, 800, 1, 800)):
            close(a[col], val, 0)
        if (a["unit_error"].max() > 1.e-12 or a["max_residual"].max() > 1.e-9
                or a["min_predictor"].min() < 1-1.e-10 or a["max_cn_gap"].max() > 1.e-7):
            raise ArithmeticError(f"Solver or projection diagnostics failed: {name}")
        if name == "field.txt":
            np.testing.assert_array_equal(a["Hy_mT"], np.arange(0, 81, 5))
            close(a["ratio"], .005, 0)
            close([a["dsxx_MPa"][0], a["dsyy_MPa"][0]], 0., 1.e-12)
            if np.any(a["dsxx_MPa"][1:] <= 0) or np.any(a["dsyy_MPa"][1:] >= 0):
                raise ArithmeticError("Unexpected sign of film stress increments")
        if data != ref:
            baseline = table(ref / name)
            for col in ("dsxx_MPa", "dsyy_MPa", "dkx_per_m", "dky_per_m", "stoney_rel", "corrected_rel"):
                close(a[col], baseline[col], 2.e-6, 1.e-5)
    thickness = table(data / "thickness.txt")
    np.testing.assert_array_equal(thickness["ratio"], RATIOS)
    close(100 * thickness["stoney_rel"], [1.10, 1.61, 5.63, 10.45], .005)
    close(100 * thickness["corrected_rel"], [.60, .61, .63, .60], .005)
    return dict(cases=23, nonzero_cases=len(comparison), max_stress_rel=stress,
                max_curvature_rel=curvature, max_thin_stoney_rel=thin,
                stoney_rel_at_80_mT=thickness["stoney_rel"].tolist(),
                corrected_rel_at_80_mT=thickness["corrected_rel"].tolist())


def snapshots(data, ref, ramp, dynamic, fixed, curve):
    peaks = []
    for offset in (0, 800):
        endpoint(data, ramp, offset)  # nodal lengths, film quadrature and coordinates
        shape, mid = [f"{name}_{ramp}_{offset}.npz" for name in ("shape", "midplane")]
        with np.load(data / shape) as s, np.load(data / mid) as m:
            row = dynamic[ramp + offset]
            close([s["t_ps"], m["t_ps"]], ramp+offset, 0)
            close(s["fit"][3:5] / 50.e-9, [row["dkx_per_m"], row["dky_per_m"]], 1.e-7)
            close(s["x_nm"], np.linspace(-400, 400, 129), 1.e-10)
            np.testing.assert_array_equal(s["du"], m["du"])
            for z, expected in ((s["uz_pm"], (3, 129, 129)), (m["uz_pm"], (129, 129))):
                if z.shape != expected or not np.isfinite(z).all():
                    raise ValueError(f"Invalid displacement samples for {ramp}, {offset}")
            peaks.append(float(np.max(np.abs(s["uz_pm"][-1]))))
            if data != ref:
                with np.load(ref / shape) as rs, np.load(ref / mid) as rm:
                    close(s["uz_pm"], rs["uz_pm"], 1.e-4, 1.e-5)
                    close(m["uz_pm"], rm["uz_pm"], 1.e-4, 1.e-5)
        replay = table(data / "static_replay.txt")
        selected = replay[(replay["tr_ps"] == ramp) & (replay["elapsed_ps"] == offset)]
        snapshot, = selected
        close(snapshot["max_abs_uz_pm"], peaks[-1], 1.e-8)
        close(snapshot["static_dkx_per_m"], curve[offset], 1.e-7)
        close(snapshot["static_dsxx_MPa"], fixed["static_dsxx_MPa"][offset], 1.e-8)
    return peaks


def transient(data, ref):
    recorded = table(data / "summary.csv")
    np.testing.assert_array_equal(recorded["ramp_ps"], rate.FIGURE_RISE_TIMES)
    observed = {}
    for i, ramp in enumerate(rate.FIGURE_RISE_TIMES):
        dynamic = rate.read(data, ramp)
        for col, value in zip(("n", "ns", "nf", "ratio", "dt_ps", "ramp_ps"), (*MESH, .1, 1, ramp)):
            close(dynamic[col], value, 0)
        fixed = rate.read_fixed(data, ramp, 1, dynamic)
        curve = rate.static_curvature(data, ramp, fixed)
        np.testing.assert_equal(curve.shape, (801,))
        summary = rate.metrics(dynamic, fixed)
        if (summary["max_cn_gap"] > 1.e-7 or summary["magnetic_residual"] > 1.e-9
                or dynamic["predictor_min"].min() < 1-1.e-10):
            raise ArithmeticError(f"Transient solver diagnostics failed for {ramp} ps")
        for key, value in summary.items():
            close(value, recorded[i][key], 1.e-12, 1.e-10)
        peaks = snapshots(data, ref, ramp, dynamic, fixed, curve)
        if data != ref:
            d0 = rate.read(ref, ramp)
            f0 = rate.read_fixed(ref, ramp, 1, d0)
            for key in ("mx", "my", "mz", "dsxx_MPa", "dsyy_MPa"):
                close(dynamic[key], d0[key], 2.e-6, 1.e-5)
            close(dynamic["dkx_per_m"], d0["dkx_per_m"], 2.e-4, 1.e-5)
            close(fixed["static_dsxx_MPa"], f0["static_dsxx_MPa"], 2.e-6, 1.e-5)
            close(curve, rate.static_curvature(ref, ramp, f0), 2.e-4, 1.e-5)
        if ramp == 50:
            close(summary["kx_end"], -1.14e-4, .005e-4)
            close([curve[0], summary["sxx_end"], summary["static_x_end"]], [77.56, .93, .44], .005)
            close(peaks[0], .080, .0005)
            close(peaks[1], 38.38, .005)
        if ramp == 3200:
            close(peaks[0], 29.77, .005)
        observed[str(ramp)] = {k: float(summary[k]) for k in PEAKS}
        observed[str(ramp)].update(surface_max_pm=peaks, dynamic_kx_end_per_m=summary["kx_end"],
                                   static_kx_end_per_m=curve[0], static_samples=len(curve))
    for key, targets, atol in zip(PEAKS, ([.967, .787, .265], [8.41, 6.41, 3.55],
                                          [4.80, 4.45, 1.18]), (.0005, .005, .005)):
        close([r[key] for r in observed.values()], targets, atol)
    return observed


def verify(data, ref):
    settings(data)
    return dict(mode="archive_checks" if data == ref else "recomputed_vs_archive",
                constant_field=constant(data / "thin_field", ref / "thin_field"),
                rise_times_ps=transient(data / "fixed_m", ref / "fixed_m"))
