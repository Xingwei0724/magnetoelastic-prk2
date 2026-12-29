"""PRK2-CN transients starting from the common bias-field equilibrium."""
import numpy as np
from direct import p, normalize, compare, write
from bending_surface import sample

HOLD = 800


def hy(t, ramp):
    return 40.*(1.-np.cos(np.pi*t/ramp)) if t < ramp else 80.


def solve(b, initial, ramp, step, out):
    m, s, u = [q.copy() for q in initial]
    v = np.zeros_like(u)
    stress = b.film_stress(s)
    ref = b.observation(stress, u)
    dt = step*1.e-12/p.TIME
    mass = b.mag.mass[:, None]
    old_m = old_stress = None
    strain = b.strain_load(m)
    e0 = .5*s@(b.A@s)
    gap = 0.
    rows, frozen = [], []
    b.mag.min_predictor = np.inf
    b.mag.max_residual = 0.
    for ps in range(0, ramp+HOLD+1, step):
        z = compare(b, m, s, u, ref)
        # Static inversions are diagnostics of the time-dependent displacement only.
        # Omit relative errors at individual times when stress increments may vanish.
        for name in ("stoney_rel", "corrected_rel", "relative_defined"):
            del z[name]
        z.update(t_ps=ps, ramp_ps=ramp, dt_ps=step, since_ramp_ps=ps-ramp,
                 Hy_mT=hy(ps, ramp), cn_gap=gap, kinetic=.5*v@(b.M@v),
                 kinetic_aJ=(.5*v@(b.M@v))*p.STRESS*p.HS**3*1.e18,
                 elastic=.5*s@(b.A@s), magnetic_residual=b.mag.max_residual,
                 predictor_min=b.mag.min_predictor if ps else 1.)
        if ps >= ramp:
            static_s, static_u = b.static(m)
            mean_s, static_k, _ = b.observation(b.film_stress(static_s), static_u)
            static_increment = (mean_s-ref[0])*1.e-6
            frozen.append(dict(t_ps=ps, since_ramp_ps=ps-ramp, ramp_ps=ramp, dt_ps=step,
                               dsxx_MPa=z["dsxx_MPa"], dsyy_MPa=z["dsyy_MPa"],
                               static_dsxx_MPa=static_increment[0], static_dsyy_MPa=static_increment[1],
                               static_dkx_per_m=static_k[0]-ref[1][0],
                               static_dky_per_m=static_k[1]-ref[1][1],
                               max_static_residual=b.residual))
        rows.append(z)
        if step == 1 and ps in (ramp, ramp+HOLD):
            du = u-initial[2]
            coeff = b.fit @ (du[b.bottom] @ b.uz.T).ravel()
            np.testing.assert_allclose(coeff[3:5]/p.HS, [z["dkx_per_m"], z["dky_per_m"]], atol=1.e-7)
            uz = sample(b, du)
            x = np.linspace(-.5, .5, uz.shape[2])*p.SPAN*p.HS*1.e9
            np.savez_compressed(out/f"shape_{ramp}_{ps-ramp}.npz", x_nm=x, uz_pm=uz,
                                hs_nm=p.HS*1.e9, hf_nm=p.HS*1.e9*b.ratio, fit=coeff, du=du,
                                ramp_ps=ramp, t_ps=ps, Hy_mT=z["Hy_mT"], m=m, coords=b.coords)
        if ps == ramp+HOLD:
            break
        if old_m is None:
            first = b.coupling(m, stress)
            second = None
        else:
            first = b.coupling(normalize(2*m-old_m), 2*stress-old_stress)
            second = b.coupling(m, stress)+mass*p.field(hy(ps, ramp))
        first += mass*p.field(hy(ps+step, ramp))
        mn = b.mag.step(m, old_m, dt, first, second)
        updated = b.strain_load(mn)
        delta = updated-strain
        sn, un, vn = b.cn(s, u, v, delta, dt)
        gap = abs((s+sn)@(b.A@(sn-s)+delta)+(v+vn)@(b.M@(vn-v)))/(2*e0)
        old_m, old_stress = m, stress
        m, s, u, v, strain = mn, sn, un, vn, updated
        stress = b.film_stress(s)
    if (max(r["cn_gap"] for r in rows)>1.e-7 or b.mag.max_residual>1.e-9
            or b.mag.min_predictor<1.-1.e-10):
        raise ArithmeticError("Failed mechanical balance or magnetic residual/length check")
    if b.residual > 1.e-7:
        raise ArithmeticError("Fixed-m stress equilibrium failed")
    write(out/f"ramp_{ramp}_dt{step}.txt", rows)
    write(out/f"fixed_m_{ramp}_dt{step}.txt", frozen)
    post = rows[ramp//step:]
    print(f"dt={step}, ramp={ramp}, at ramp end kx={post[0]['dkx_per_m']:.4f}, "
          f"sxx={post[0]['dsxx_MPa']:.4f}, static={frozen[0]['static_dsxx_MPa']:.4f}, "
          f"peak post-ramp kinetic={max(r['kinetic_aJ'] for r in post):.6g} aJ", flush=True)
