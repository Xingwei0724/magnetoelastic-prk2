"""Verify Figure 10 from the two field endpoints and independent equilibrium data."""
import numpy as np
from check_held_field import by_case, key, pair, read


def run(out, mesh_size=(16,6,2)):
    fields = {(.005, h) for h in range(0, 81, 5)}
    ratios = (.005, .01, .05, .1)
    ends = {(r, 80) for r in ratios}
    cases = fields | ends | {(r, 0) for r in ratios}
    history = {k: [] for k in cases}
    for sample in read(out/"history.txt"):
        history[key(sample)].append(sample)
    for samples in history.values():
        np.testing.assert_array_equal([s["t_ps"] for s in samples],np.arange(0,801,40))
    field = by_case(out/"field.txt",fields)
    thickness = by_case(out/"thickness.txt",ends)
    if field[.005,80] != thickness[.005,80]:
        raise ValueError("Inconsistent common endpoint")
    held = {**field, **thickness}
    static = by_case(out/"stationary.txt",cases)
    checks = by_case(out/"stationary_comparison.txt", {k for k in cases if k[1]})
    if max(s["torque_rel"] for s in static.values()) >= 1.e-9:
        raise ArithmeticError("Unconverged stationary reference")
    for k, chk in checks.items():
        baseline = (k[0],0)
        end = held[k]
        np.testing.assert_equal([end[col] for col in ("Hx_mT","dt_ps","steps","n","ns","nf")],
                                [20,1,800,*mesh_size])
        for label, cols in (("stress",("sxx_MPa","syy_MPa")),
                            ("curvature",("kx_per_m","ky_per_m"))):
            delta = pair(history[k][-1],cols)-pair(history[baseline][-1],cols)
            np.testing.assert_allclose(delta,pair(end,["d"+col for col in cols]),atol=1.e-10)
            ref = pair(static[k],cols)-pair(static[baseline],cols)
            np.testing.assert_allclose(chk[label+"_rel"],np.linalg.norm(delta-ref)/np.linalg.norm(ref),
                                       atol=1.e-11)
        stress = pair(end,["dsxx_MPa","dsyy_MPa"])
        curve = pair(end,["dkx_per_m","dky_per_m"])
        estimate = (50.e-9*70.e3/(6*k[0]*(1-.22**2)))*(curve+.22*curve[::-1])
        np.testing.assert_allclose(estimate,pair(end,["stoney_x_MPa","stoney_y_MPa"]))
        actual = np.linalg.norm(estimate-stress)/np.linalg.norm(stress)
        np.testing.assert_allclose([chk["stoney_rel"],end["stoney_rel"]],actual)
    print("Trajectories, nonzero pairs:",len(history),len(checks))
    for metric in ("stress_rel","curvature_rel"):
        print(metric,100*max(c[metric] for c in checks.values()),"%")
    print("Stoney maxima at r=.005:",100*max(checks[k]["stoney_rel"] for k in fields if k[1]),"%")
    print("Stoney at 80 mT:",[round(thickness[r,80]["stoney_rel"]*100,4) for r in ratios])
    # The sum and difference modes have moduli E/(1-nu) and E/(1+nu).
    corrected = []
    for r in ratios:
        row = thickness[r,80]
        xx, yy = pair(row,["stoney_x_MPa","stoney_y_MPa"])
        mu, lam = 54., 172.
        ef = mu*(3*lam+2*mu)/(lam+mu)
        nuf = lam/(2*(lam+mu))
        plus, minus = [(xx+sign*yy)*(1+r**3*ef*(1-sign*.22)/(70*(1-sign*nuf)))/(1+r)
                       for sign in (1,-1)]
        est = np.array([plus+minus,plus-minus])/2
        stress = pair(row,["dsxx_MPa","dsyy_MPa"])
        rel = np.linalg.norm(est-stress)/np.linalg.norm(stress)
        np.testing.assert_allclose(est,pair(row,["corrected_x_MPa","corrected_y_MPa"]))
        np.testing.assert_allclose(rel,row["corrected_rel"])
        corrected.append(round(100*rel,4))
    print("Finite thickness at 80 mT:",corrected)
