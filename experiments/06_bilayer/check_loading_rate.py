"""Read and verify the three transient histories."""
import numpy as np
import initial_data as p

FIGURE_RISE_TIMES = (50, 800, 3200)


def read(out, ramp, dt=1):
    path = out/f"ramp_{ramp}_dt{dt}.txt"
    data = np.genfromtxt(path, names=True, delimiter="\t")
    if not np.isfinite(np.asarray(data.tolist())).all():
        raise ArithmeticError(f"Non-finite data in {path}")
    np.testing.assert_array_equal(data["t_ps"], np.arange(0, ramp+801, dt))
    np.testing.assert_allclose(data["Hy_mT"], 40*(1.-np.cos(np.pi*np.minimum(data["t_ps"]/ramp, 1.))))
    np.testing.assert_allclose(data["Hx_mT"], 20.)
    np.testing.assert_allclose(data["since_ramp_ps"], data["t_ps"]-ramp)
    curv = np.vstack([data["dkx_per_m"], data["dky_per_m"]])
    # Independent check in the symmetric and antisymmetric normal modes.
    for sign in (1., -1.):
        def modulus(mat):
            return mat[0]/(1.-sign*mat[1])
        coef = p.HS*(modulus(p.BASE)+.1**3*modulus(p.FILM))/(.6*1.1)
        np.testing.assert_allclose(data["corrected_x_MPa"]+sign*data["corrected_y_MPa"],
                                   coef*(curv[0]+sign*curv[1])*1.e-6, atol=2.e-12)
    if np.max(data["unit_error"])>1.e-12 or data["kinetic_aJ"].min() < -1.e-15:
        raise ArithmeticError("Unit-length or kinetic energy check failed")
    return data


def read_fixed(out, ramp, dt, data):
    fixed = np.genfromtxt(out/f"fixed_m_{ramp}_dt{dt}.txt", names=True, delimiter="\t")
    d = data[data["since_ramp_ps"]>=0]
    for key in ("t_ps","ramp_ps","dt_ps","since_ramp_ps","dsxx_MPa","dsyy_MPa"):
        np.testing.assert_array_equal(fixed[key], d[key])
    if not np.isfinite(np.asarray(fixed.tolist())).all() or max(fixed["max_static_residual"])>1.e-7:
        raise ArithmeticError("Fixed-m equilibrium check failed")
    return fixed


def metrics(data, fixed):
    d = data[data["since_ramp_ps"]>=0]
    def pair(x,y):
        return np.stack([d[x],d[y]],axis=1)
    def rms(x):
        w = np.ones(len(x))
        w[[0,-1]] = .5
        return np.sqrt(np.average(np.sum(x*x,axis=1),weights=w))
    s = pair("dsxx_MPa","dsyy_MPa")
    static = np.column_stack((fixed["static_dsxx_MPa"],fixed["static_dsyy_MPa"]))
    return dict(ramp_ps=d["ramp_ps"][0],dt_ps=d["dt_ps"][0],mx_end=d["mx"][0],
                my_end=d["my"][0],mz_end=d["mz"][0],sxx_end=s[0,0],static_x_end=static[0,0],
                kx_end=d["dkx_per_m"][0],ky_end=d["dky_per_m"][0],
                peak_mz=max(abs(d["mz"])),peak_kin_aJ=max(d["kinetic_aJ"]),
                peak_sxx_MPa=max(abs(s[:,0])),peak_gap_x_MPa=max(abs(s[:,0]-static[:,0])),
                rms_stress_MPa=rms(s),
                rms_gap_MPa=rms(s-static),rel_gap=rms(s-static)/rms(s),
                max_static_residual=max(fixed["max_static_residual"]),max_cn_gap=max(data["cn_gap"]),
                unit_error=max(data["unit_error"]),magnetic_residual=max(data["magnetic_residual"]))


def static_curvature(out, tr, fixed):
    # Older runs archived only the two stress components. Use the independently
    # replayed history after checking its time grid and fixed-m stress.
    key = "static_dkx_per_m"
    if key in fixed.dtype.names:
        return fixed[key]
    path = out/"curvature_replay"/f"fixed_m_{tr}_dt1.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing static curvature history for Figure 12(c): {path}")
    replay = np.genfromtxt(path, names=True, delimiter="\t")
    for col in ("t_ps", "since_ramp_ps", "dt_ps", "ramp_ps"):
        np.testing.assert_array_equal(replay[col],fixed[col])
    for col in ("static_dsxx_MPa","static_dsyy_MPa","dsxx_MPa","dsyy_MPa"):
        np.testing.assert_allclose(replay[col],fixed[col],atol=1.e-8,rtol=1.e-10)
    if not np.isfinite(replay[key]).all() or replay["max_static_residual"].max()>1.e-7:
        raise ArithmeticError("Unverified static curvature history")
    return replay[key]
