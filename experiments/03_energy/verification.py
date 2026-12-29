"""Check energy identities and archived trajectories, including small positive increments."""
import csv
from pathlib import Path
import numpy as np

REFERENCE = Path(__file__).resolve().parents[2]/"reference_data/03"
EXCHANGE = "prk2_bdf2_exchange"
BOUNDS = "energy_boundedness"
LAMBDA = "lambda_consistency"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(data, name, kind):
    filename = data/name/f"{name}_{kind}.txt"
    with filename.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader((row for row in stream if not row.startswith("#")), delimiter="\t"))
    for row in rows:
        for key, val in row.items():
            if key in ("phase", "method", "study") or (key == "linear_residual" and row["step"] == "0"):
                continue
            require(np.isfinite(float(val)), f"Non-finite {key} in {filename.name}")
    return rows


def verify(data, quick=False):
    mode = "quick" if quick else ("archive" if data == REFERENCE else "recomputed")
    result = dict(mode=mode, max_balance_residual=0., max_unit_error=0., cases=[])
    for name, expected in [(EXCHANGE, 2), (BOUNDS, 3 if quick else 5), (LAMBDA, 2 if quick else 4)]:
        summaries, rows = [load(data, name, k) for k in ("summary","history")]
        require(len(summaries) == expected, f"Wrong number of cases for {name}")
        require(len(rows) == sum(1+int(s["num_steps"]) for s in summaries), f"Incomplete history {name}")
        if not quick:
            refs, baseline = [load(REFERENCE, name, k) for k in ("summary","history")]
            for key in ("case","method","n","num_steps","step","phase"):
                require([r[key] for r in rows] == [r[key] for r in baseline], f"{name}: {key}")
            for key in ("dt","time","lam","kappa","eta","exchange","elastic","kinetic","total",
                        "cumulative_damping","cumulative_velocity_term"):
                np.testing.assert_allclose([float(r[key]) for r in rows], [float(r[key]) for r in baseline],
                                           rtol=2.e-7, atol=2.e-11, err_msg=f"{name}: {key}")
            for key in ("T","n","num_steps","dt","A_ex","alpha","mu","lam","kappa","eta",
                        "quadrature_degree","theta_amplitude"):
                np.testing.assert_allclose([float(r[key]) for r in summaries], [float(r[key]) for r in refs],
                                           rtol=1e-12, err_msg=f"{name}: {key}")
        for index, s in enumerate(summaries, 1):
            rec = [r for r in rows if r["case"] == str(index)]
            def vals(key):
                return np.array([float(r[key]) for r in rec])
            expected_method = "BDF2" if name == EXCHANGE and index == 2 else "PRK2"
            require(int(s["case"]) == index and s["method"] == expected_method and
                    all(r["method"] == expected_method for r in rec), "Wrong case or method")
            require(int(s["n"]) == (2 if quick else 8), "Wrong mesh")
            np.testing.assert_array_equal(vals("step"), np.arange(int(s["num_steps"])+1))
            np.testing.assert_allclose(vals("time"), vals("step")*float(s["dt"]), atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(vals("total"), vals("exchange")+vals("elastic")+vals("kinetic"),
                                       atol=1e-13, rtol=1e-13)
            threshold = 1e-12 * max(1.,np.max(abs(vals("total"))))
            for key in ("total", "exchange", "elastic", "kinetic"):
                energy = vals(key)
                np.testing.assert_allclose(np.diff(energy), vals(key+"_increment")[1:], rtol=1e-10, atol=1e-14)
                np.testing.assert_allclose([float(s[key+"_initial"]),float(s[key+"_final"])],
                                           energy[[0,-1]], rtol=1e-12, atol=1e-14)
                if key in ("total", "exchange"):
                    require(int(s["positive_"+key+"_increments"]) == np.count_nonzero(np.diff(energy)>threshold),
                            f"{name}: incorrect {key} increment count")
            residual = max(float(max(abs(vals(k)))) for k in ("magnetic_residual","mechanical_residual","total_residual"))
            defect = float(max(abs(vals("unit_error"))))
            require(residual <= 2e-10 and defect <= 2e-12, f"{name}: balance or unit constraint")
            require(min(vals("projection_loss")) >= -2e-11, f"{name}: projection loss")
            require(max(float(r["linear_residual"]) for r in rec[1:]) <= 1e-8, "Linear solve residual")
            result["max_balance_residual"] = max(result["max_balance_residual"], residual)
            result["max_unit_error"] = max(result["max_unit_error"], defect)
            quantity = "exchange" if name == EXCHANGE else "total"
            increments = np.diff(vals(quantity))
            pos = (1 + np.flatnonzero(increments > threshold)).tolist()
            if name == EXCHANGE and expected_method == "PRK2":
                require(not pos, "PRK2 exchange energy increased")
            if not quick:
                if expected_method == "BDF2":
                    require(pos == [3], "Expected BDF2 exchange-energy increase at step 3")
                elif s.get("study") == "long_time":
                    require(len(pos) == 26 and 0 < max(increments) < 1e-7, "Unexpected long-time trajectory")
                    require(max(vals("total")) <= vals("total")[0]+threshold, "Initial energy exceeded")
                else:
                    require(not pos, f"Unexpected {quantity} increase in {name}")
            result["cases"].append(dict(study=s.get("study",name), method=s["method"], steps=len(rec)-1,
                                        lam=float(s["lam"]), energy=quantity, positive_steps=pos,
                                        max_increment=float(max(increments)), final=float(vals(quantity)[-1])))
    return result
