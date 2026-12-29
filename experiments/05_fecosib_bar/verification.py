"""Cross-check the FeCoSiB scan files, sparse field snapshots and manuscript values."""
import csv
import json
from pathlib import Path

import numpy as np
import parameters as p

REFERENCE = Path(__file__).resolve().parents[2] / "reference_data/05"
COMPONENTS = ("m_x", "m_y", "m_z", "u_x", "u_y", "u_z")


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path, control):
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream)[2:])
        data = list(csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t"))
    require(meta["complete"] and all(row["method"] == "hu" for row in data), path.name)
    values = np.array([[float(r[c]) for c in (control, "step", "time_ns", *COMPONENTS)] for r in data])
    require(np.isfinite(values).all(), f"Nonfinite values in {path.name}")
    return meta, values


class BarGrid:
    """Index Q1 nodes and average local Q2 traces by their material coordinates."""

    def __init__(self, path, cells):
        self.cells = np.array(cells)
        with np.load(path) as mesh:
            xyz, q2 = mesh["xyz"], mesh["q2_xyz"]
            self.pm = float(mesh["ell_ex_m"])*1e12
            np.testing.assert_allclose([mesh["ell_ex_m"], mesh["stress_scale_Pa"]], [p.ELL, p.S0])
            # Figure 5 uses these vertex keys. Check the correspondence explicitly.
            corners = mesh["q2_corner_indices"]
            keys = mesh["displacement_vertex_keys"]
            np.testing.assert_allclose(q2[:, corners], xyz[keys], atol=2e-11, rtol=0.)
            points = mesh["q2_reference_points"]
            self.simpson = np.prod(np.where(np.isclose(points, .5), 4., 1.), axis=1)/216.
        node = self.indices(xyz, 1)
        self.order = np.argsort(node)
        np.testing.assert_array_equal(node[self.order], np.arange(np.prod(self.cells+1)))
        self.traces = self.indices(q2.reshape(-1, 3), 2)
        self.count = np.bincount(self.traces, minlength=np.prod(2*self.cells+1))
        require(np.all(self.count > 0), "Missing Q2 display points")

    def indices(self, xyz, degree):
        shape = degree*self.cells+1
        spacing = np.array([20., 6., 6.])/(shape-1)
        ijk = np.rint(xyz/spacing).astype(int)
        np.testing.assert_allclose(xyz, ijk*spacing, atol=2e-11, rtol=0.)
        return np.ravel_multi_index(ijk.T, shape, order="F")

    def displacement_pm(self, u):
        total = np.zeros((len(self.count), 3))
        np.add.at(total, self.traces, u.reshape(-1, 3))
        return (total/self.count[:, None]*self.pm).reshape(*(2*self.cells[::-1]+1), 3)


def compare_field(report, name, actual, expected, atol, case, step):
    """Test each plotted component, keeping separate diagnostics for archive-only runs."""
    require(np.isfinite(actual).all(), f"Nonfinite {name}")
    entry = report.setdefault(name, dict(frames=0, shape=list(actual.shape)))
    entry["frames"] += 1
    if expected is not None:
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=atol, equal_nan=False,
                                   err_msg=f"{name}, {case.name}, step {step}")
        entry["max_abs_error"] = max(entry.get("max_abs_error", 0.),
                                     float(np.max(np.abs(actual-expected))))


def verify(data, quick=False):
    steps = p.QUICK_STEPS if quick else p.STEPS
    cells = p.QUICK_CELLS if quick else p.CELLS
    nx, ny, nz = cells
    n = int(np.prod(cells))
    nodal_shape = (nz+1, ny+1, nx+1)
    weights = np.ones(nodal_shape)
    for dim in range(3):
        weights.swapaxes(0, dim)[[0,-1]] *= .5
    times = np.arange(0, steps+1, 1 if quick else p.SAMPLE_EVERY)
    roots, minima, result = [], [], {}
    archived = data == REFERENCE
    result["mode"] = "quick" if quick else ("archive" if archived else "recomputed")
    result["steps"] = steps
    result["cells"] = list(cells)
    result["max_nodal_length_error"] = 0.
    if not quick:
        result["spatial_fields"] = spatial = {}
    np.testing.assert_allclose([p.ELL*1e9, 1e12/p.TIME_SCALE, p.ETA, p.MU, p.LAM, p.KAPPA],
                               [3.26, 3.01, 3270., 19100., 60800., 4.50e-5], rtol=.002)
    for name, control, folder, loads in (
        ("direct", "field_mT", "direct_fields", np.array(p.FIELDS)*p.MU0*p.MS*1e3),
        ("inverse_transverse", "traction_Pa", "inverse_fields", p.TRACTIONS_PA)
    ):
        direct = name == "direct"
        meta, values = read(data/(name+".txt"), control)
        require(meta["cells"] == list(cells) and meta["steps"] == steps and meta["experiment"] == name, name)
        np.testing.assert_allclose([meta[k] for k in ("alpha","ell_ex_m","stress_scale_Pa","eta","kappa",
                                                       "mu_Pa","lambda_Pa","time_ns")],
                                   [p.ALPHA,p.ELL,p.S0,p.ETA,p.KAPPA,p.MU_PA,p.LAM_PA,steps*p.TIME_NS/p.STEPS],
                                   rtol=1e-12)
        if not quick:
            refmeta, ref = read(REFERENCE/(name+".txt"), control)
            for key in ("magnetic_options", "elasticity_options", "quadrature_degree", "magnetic_space"):
                require(meta[key] == refmeta[key], f"{name} changed {key}")
            np.testing.assert_allclose(values[:,3:6], ref[:,3:6], rtol=1e-5, atol=1e-10)
            np.testing.assert_allclose(values[:,6:], ref[:,6:], rtol=1e-5, atol=5e-13)
        defect = meta.get("max_nodal_length_error", 0.)
        require(0. <= defect <= 1.e-12, "Nodal length constraint violated")
        result["max_nodal_length_error"] = max(defect, result["max_nodal_length_error"])
        values = values.reshape(3, len(times), -1)
        np.testing.assert_allclose(values[:,0,3:6], [[1.,0.,0.]]*3, atol=1e-11, rtol=1e-11)
        result[name+"_terminal_averages_m_u"] = values[:,-1,3:].tolist()
        if not quick:
            expected_mz = [0., -.099415756, -.230268627] if direct else [0., -5.282714e-7, -1.056543e-6]
            np.testing.assert_allclose(values[:,-1,5], expected_mz, atol=1.e-10, rtol=1.e-5)
        grid = BarGrid(data/folder/"mesh.npz", cells)
        compare = not (quick or archived)
        if compare:
            reference_grid = BarGrid(REFERENCE/folder/"mesh.npz", cells)
        for i, load in enumerate(loads):
            np.testing.assert_allclose(values[i,:,0], load, rtol=1e-12)
            np.testing.assert_array_equal(values[i,:,1], times)
            np.testing.assert_allclose(values[i,:,2], times*p.TIME_NS/p.STEPS, rtol=1e-11)
            if direct and i == 0:
                continue
            case = data/folder/f"case_{i if direct else i+1:02d}"
            desc = json.loads((case/"case.json").read_text(encoding="utf-8"))
            np.testing.assert_allclose(desc[control], load)
            frames = {0, steps//4, steps//2, steps} if direct else ({0, steps} if i == 0 else {steps})
            for step in sorted(frames):
                with np.load(case/"fields"/f"step_{step:04d}.npz") as snapshot:
                    np.testing.assert_allclose([snapshot["step"],snapshot["time_ns"]],
                                               [step, step*p.TIME_NS/p.STEPS])
                    m, u = snapshot["m"], snapshot["u_q2"]
                    for x, shape in ((m, (weights.size,3)), (u,(n,27,3)),
                                     (snapshot["sigma_center"], (n,6)), (snapshot["v_center"], (n,3))):
                        require(x.shape == shape and np.isfinite(x).all(), f"Bad snapshot {case.name} {step}")
                m = m[grid.order]
                defect = float(abs(np.linalg.norm(m, axis=1)-1.).max())
                require(defect <= 1e-12, "Non-unit snapshot magnetization")
                result["max_nodal_length_error"] = max(defect, result["max_nodal_length_error"])
                avg = np.average(m, axis=0, weights=weights.ravel())
                np.testing.assert_allclose(avg, values[i, np.searchsorted(times,step),3:6],
                                           rtol=1e-5, atol=1e-10)
                np.testing.assert_allclose(grid.simpson @ u.mean(axis=0), values[i,np.searchsorted(times,step),6:],
                                           rtol=1e-5, atol=5.e-13)
                if quick:
                    continue
                mag = m.reshape(*nodal_shape, 3)
                if direct or step == 0:
                    disp = grid.displacement_pm(u)
                if compare:
                    path = REFERENCE/folder/case.name/"fields"/f"step_{step:04d}.npz"
                    with np.load(path) as ref_frame:
                        ref_mag = ref_frame["m"][reference_grid.order].reshape(*nodal_shape, 3)
                        if direct or step == 0:
                            ref_disp = reference_grid.displacement_pm(ref_frame["u_q2"])
                if not direct and step == 0:
                    vertices = disp[::2, ::2, ::2]
                    compare_field(spatial, "fig5_vertex_u_pm", vertices,
                                  ref_disp[::2, ::2, ::2] if compare else None, 1e-6, case, step)
                    tip_mean = vertices[:, :, -1, 0].mean()
                    np.testing.assert_allclose(tip_mean, 1.92, rtol=0., atol=.005)
                    result["initial_axial_tip_mean_pm"] = float(tip_mean)
                if direct and step == 0:
                    initial = disp
                    if compare:
                        ref_initial = ref_disp
                    compare_field(spatial, "fig7_initial_u_pm", initial,
                                  ref_initial if compare else None, 1e-6, case, step)
                if direct and step > 0:
                    # Figure 7 displays the y=3 Q2 section and five Q1 centerline arrows.
                    delta = disp[:, ny] - initial[:, ny]
                    compare_field(spatial, "fig7_section_delta_u_pm", delta,
                                  ref_disp[:, ny]-ref_initial[:, ny] if compare else None,
                                  1e-6, case, step)
                    arrows = (nz//2, ny//2, [4, 12, 20, 28, 36])
                    compare_field(spatial, "fig7_centerline_m", mag[arrows],
                                  ref_mag[arrows] if compare else None, 1e-10, case, step)
                    if step == steps:
                        minima.append(float(delta[..., 2].min()))
                if not direct and step == steps:
                    section = mag[nz//2, :, :, 2]
                    compare_field(spatial, "fig9_section_mz", section,
                                  ref_mag[nz//2, :, :, 2] if compare else None, 1e-10, case, step)
                    row = section[:, nx//2]
                    require(np.all(np.diff(row)>0) and row[0]<0<row[-1], "Ambiguous zero crossing")
                    roots.append(float(np.interp(0., row, np.linspace(0,6*p.ELL*1e9,ny+1))))
        require(np.all(np.diff(values[:,-1,5])<0.), "Mean m_z must decrease with applied load")
    if not quick:
        np.testing.assert_allclose(roots, [9.77205,10.93861,12.15664], rtol=0., atol=.001)
        np.testing.assert_allclose(minima, [-.570324,-1.305078], rtol=0., atol=.0001)
        result.update(zero_crossings_nm=roots, final_midplane_min_delta_uz_pm=minima)
    return result
