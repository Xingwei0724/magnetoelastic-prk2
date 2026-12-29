"""Assemble and check the refined data for Figures 10-12."""
import csv
import hashlib
import numpy as np
import check_loading_rate as rate
import check_thin_field
from bending_surface import sample_midplanes
from check_held_field import read, pair
from direct import Bilayer, compare, metadata, p, write
from refined import HERE, MESH, OUT, RATIOS, FIELDS, FIELD_RATIO

OBS = ("sxx_MPa", "syy_MPa", "kx_per_m", "ky_per_m")


def increment(row, base):
    # Only absolute observables in the individual runs have a physical reference.
    # Subtract the matching bias state before either curvature inversion.
    d = pair(row, OBS)-pair(base, OBS)
    for col, value in zip(OBS, d):
        row["d"+col] = value
    denominator = np.linalg.norm(d[:2])
    assert bool(denominator) == bool(row["Hy_mT"])
    row["relative_defined"] = int(bool(denominator))
    for name, estimate in zip(("stoney","corrected"), p.invert(d[2:], row["ratio"])):
        estimate = estimate*1.e-6
        row[name+"_x_MPa"], row[name+"_y_MPa"] = estimate
        row[name+"_rel"] = np.linalg.norm(estimate-d[:2])/denominator if denominator else 0.
    return d


def constant():
    out = OUT/"thin_field"
    field, thickness, reference, history, checks = [], [], [], [], []
    for r in RATIOS:
        folder = OUT/"cases"/f"r{r:g}"
        for hy in (FIELDS if r == FIELD_RATIO else (0,80)):
            stem = folder/f"h{hy}"
            row, = read(stem/"end.txt")
            ref, = read(stem/"stationary.txt")
            for state in (row,ref):
                np.testing.assert_equal(pair(state,["n","ns","nf","ratio","Hy_mT"]),[*MESH,r,hy])
            history.extend(read(stem/"history.txt"))
            if hy == 0:
                base, steady = row.copy(), ref.copy()
            d, e = increment(row,base), increment(ref,steady)
            reference.append(ref)
            if r == FIELD_RATIO:
                field.append(row)
            if hy == 80:
                thickness.append(row)
            if hy:
                checks.append(dict(ratio=r,Hy_mT=hy,stoney_rel=row["stoney_rel"],
                                   stress_rel=np.linalg.norm(d[:2]-e[:2])/np.linalg.norm(e[:2]),
                                   curvature_rel=np.linalg.norm(d[2:]-e[2:])/np.linalg.norm(e[2:])))
    for name, data in (("field",field),("thickness",thickness),("history",history),
                       ("stationary",reference),("stationary_comparison",checks)):
        write(out/(name+".txt"),data)
    metadata(out/"held_field.json",mesh=MESH,dt_ps=1.,steps=800,ratios=RATIOS,
             fields_mT=FIELDS,field_ratio=FIELD_RATIO)
    check_thin_field.run(out,MESH)


def transient():
    out = OUT/"fixed_m"
    table, snapshots = [], []
    b = Bilayer(*MESH,.1)
    try:
        with np.load(out/"bias.npz") as bias:
            s0,u0 = b.static(bias["m"])
            np.testing.assert_array_equal(bias["v"],np.zeros_like(u0))
            for a, key in ((s0,"s"),(u0,"u")):
                np.testing.assert_allclose(a,bias[key],atol=1.e-12)
            ref = b.observation(b.film_stress(bias["s"]),bias["u"])
            initial = compare(b,bias["m"],bias["s"],bias["u"],ref)
        for tr in rate.FIGURE_RISE_TIMES:
            data = rate.read(out,tr)
            for name, val in zip(("n","ns","nf","ratio","dt_ps","ramp_ps"),(*MESH,.1,1,tr)):
                np.testing.assert_allclose(data[name],val)
            for key in (*OBS,"mx","my","mz"):
                np.testing.assert_allclose(data[key][0],initial[key],atol=1.e-12)
            fixed = rate.read_fixed(out,tr,1,data)
            rec = rate.metrics(data,fixed)
            table.append(rec)
            print(tr, "peak mz, peak stress, max abs stress gap, end stress, static stress, end kx",
                  *(float(rec[k]) for k in ("peak_mz","peak_sxx_MPa","peak_gap_x_MPa",
                                            "sxx_end","static_x_end","kx_end")))
            for offset in (0,800):
                row = data[tr+offset]
                with np.load(out/f"shape_{tr}_{offset}.npz") as snap:
                    m, du = snap["m"], snap["du"]
                    np.testing.assert_array_equal(snap["coords"],b.coords)
                    np.testing.assert_allclose(np.linalg.norm(m,axis=1),1.,atol=1.e-12,rtol=0.)
                    np.testing.assert_allclose(b.mag.mass@m/b.mag.mass.sum(),pair(row,["mx","my","mz"]),atol=1.e-12)
                    coeff = b.fit @ (du[b.bottom] @ b.uz.T).ravel()
                    np.testing.assert_allclose(coeff,snap["fit"],atol=1.e-13)
                    np.testing.assert_allclose(coeff[3:5]/p.HS,pair(row,["dkx_per_m","dky_per_m"]),atol=1.e-7)
                    s,u = b.static(m)
                    static = compare(b,m,s,u,ref)
                    for key in ("dsxx_MPa","dsyy_MPa"):
                        np.testing.assert_allclose(static[key],fixed["static_"+key][offset],atol=1.e-8)
                    peak = np.max(np.abs(snap["uz_pm"][-1]))
                    print(tr,offset,"surface max (pm), static kx",peak,static["dkx_per_m"])
                    snapshots.append(dict(tr_ps=tr,elapsed_ps=offset,max_abs_uz_pm=peak,
                                          dkx_per_m=row["dkx_per_m"],static_dkx_per_m=static["dkx_per_m"],
                                          dsxx_MPa=row["dsxx_MPa"],static_dsxx_MPa=static["dsxx_MPa"]))
        assert b.residual < 1.e-7
    finally:
        b.close()
    sample_midplanes(out,MESH)
    write(out/"static_replay.txt",snapshots)
    with (out/"summary.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    metadata(out/"loading_rate.json",mesh=MESH,ratio=.1,ramps_ps=rate.FIGURE_RISE_TIMES,
             hold_ps=800,steps_ps=[1],final_mT=80.,
             postprocessing={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                             for name in ("check_thin_field.py","bending_surface.py","plot_film_vectors.py",
                                          "plot_loading_rate.py","plot.py")})


if __name__ == "__main__":
    constant()
    transient()
