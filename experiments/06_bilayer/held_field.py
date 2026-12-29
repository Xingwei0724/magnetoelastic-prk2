"""Held-field PRK2-CN trajectories for Figure 10."""
from direct import p, normalize, np


def torque(b, m, s, field):
    # Full effective field, including exchange and the Hu stress feedback.
    mag = b.mag
    load = b.coupling(m, b.film_stress(s)) - mag.exchange*(mag.stiffness @ m)
    h = field + load/mag.mass[:, None]
    return np.max(np.linalg.norm(np.cross(m, h), axis=1))/np.linalg.norm(field)


def trajectory(b, hy, dt_ps, steps):
    dt = dt_ps*1.e-12/p.TIME
    field = p.field(hy)
    applied = b.mag.mass[:, None]*field
    m = np.tile(field/np.linalg.norm(field), (len(b.mag.mass), 1))
    # One initial elastic solve with prescribed magnetization, no magnetic minimization.
    s, u = b.static(m)
    v = np.zeros_like(u)
    e0 = .5*s@(b.A@s)
    sigma = b.film_stress(s)
    e = b.strain_load(m)
    history = []
    m_prev = sigma_prev = None
    b.mag.min_predictor, b.mag.max_residual = np.inf, 0.
    max_gap = 0.
    for j in range(steps+1):
        if j % max(1, steps//20) == 0 or j == steps:
            sig, k, _ = b.observation(sigma, u)
            history.append(dict(ratio=b.ratio, Hy_mT=hy, step=j, t_ps=j*dt_ps,
                                torque_rel=torque(b, m, s, field),
                                kinetic_over_initial=.5*v@(b.M@v)/e0,
                                sxx_MPa=sig[0]/1.e6, syy_MPa=sig[1]/1.e6,
                                kx_per_m=k[0], ky_per_m=k[1]))
        if j == steps:
            break
        current = applied + b.coupling(m, sigma)
        if j == 0:
            m_next = b.mag.step(m, None, dt, current)
        else:
            first = applied + b.coupling(normalize(2*m-m_prev), 2*sigma-sigma_prev)
            m_next = b.mag.step(m, m_prev, dt, first, current)
        e_next = b.strain_load(m_next)
        delta = e_next-e
        sn, un, vn = b.cn(s, u, v, delta, dt)
        gap = abs((s+sn)@(b.A@(sn-s)+delta) + (v+vn)@(b.M@(vn-v)))/(2*e0)
        max_gap = max(max_gap, gap)
        s, u, v, e = sn, un, vn, e_next
        m_prev, m = m, m_next
        sigma_prev, sigma = sigma, b.film_stress(s)
    if (max_gap > 1.e-7 or b.mag.max_residual > 1.e-9 or b.mag.min_predictor < 1-1.e-10
            or b.residual > 1.e-7):
        raise ArithmeticError("Initial equilibrium, CN balance, magnetic solve or projection failed")
    diag = dict(Hy_mT=hy, dt_ps=dt_ps, steps=steps, t_ps=steps*dt_ps,
                initial_torque=history[0]["torque_rel"], final_torque=history[-1]["torque_rel"],
                max_cn_gap=max_gap, max_residual=b.mag.max_residual,
                min_predictor=b.mag.min_predictor, kinetic_over_initial=history[-1]["kinetic_over_initial"])
    return (m, s, u), history, diag
