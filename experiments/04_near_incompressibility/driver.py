"""Hu vs. continuous Q2 displacement. Figures 3 and 4."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from timing_records import validate_trial

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "reference_data" / "04"
FIELDS = ("u_L2","sigma_dev_L2","pressure_L2","m_L2","stress_torque_L2","traction_jump_weighted_L2")
CASES = [(8,1),(8,10),(16,1),(16,10)]


def require(ok, key):
    if not ok:
        raise ValueError(f"Check failed: {key}")


def rows(path, sep=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader((s for s in stream if not s.startswith("#")), delimiter=sep))


def scan(path, n):
    table = {}
    for row in rows(path / f"comparison_n{n}.txt", "\t"):
        key = (row["backend"], float(row["lambda"]))
        require(key not in table and int(row["mesh_n"]) == n and int(row["steps"]) == 10, key)
        require(float(row["T"]) == 0.02 and float(row["kappa"]) == 0.15 and
                float(row["h"]) == 1/n and float(row["shear_amplitude"]) == 1, key)
        require(0 <= float(row["unit_error"]) < 1e-12, (key, "nodal length"))
        table[key] = {field: float(row[field]) for field in FIELDS}
        require(all(math.isfinite(x) and x >= 0 for x in table[key].values()), key)
    require(set(table) == {(b, l) for b in ("hu", "q2") for l in (1, 100, 1e4, 1e6)}, "scan grid")
    return table


def check_scan(data, n=16):
    measured = scan(data, n)
    maxima = {}
    if n == 16:
        for case, target in scan(REF, n).items():
            for field, value in target.items():
                x = measured[case][field]
                if case[0] == "hu" and field == "traction_jump_weighted_L2":
                    require(x < 1e-9, (case, field, x))
                    continue
                require(math.isclose(x, value, rel_tol=1e-4, abs_tol=1e-12), (case, field, x, value))
                maxima[field] = max(maxima.get(field, 0), abs(x-value)/max(abs(value), 1e-12))
    return {"scan_cases": len(measured), "max_relative_differences": maxima}


def timings(data, n, lam, mechanics=None):
    folder = data / "work_precision" / f"n{n}" / f"lambda{lam}"
    groups = {}
    count = 1 if n == 2 else 3
    levels = [2] if n == 2 else [5, 10, 20, 40]
    for r in rows(folder / "timings.csv"):
        key = r["variant"], int(r["steps"])
        repeats = groups.setdefault(key, {})
        idx = int(r["repeat"])
        require(idx not in repeats and 1 <= idx <= count, (key, idx))
        validate_trial(r, n, lam)
        repeats[idx] = r
    require(set(groups) == {(b,t) for b in ("hu", "q2_zero_lift") for t in levels}, "timing grid")
    result = {}
    for r in rows(folder / "summary.csv"):
        key = r["variant"], int(r["steps"])
        rep = list(groups[key].values())
        require(key not in result and len(rep) == int(r["repeats"]) == count, key)
        require((int(r["mesh_n"]), float(r["lambda"]), float(r["dt"])) == (n, lam, 0.02/key[1]), key)
        dofs = int(r["elastic_dofs"])
        require(all(int(v["elastic_dofs"]) == dofs for v in rep), (key, "dofs"))
        for label, source, func in [("m_L2","m_L2",median), ("total_median_s","total_s",median),
                                    ("total_min_s","total_s",min), ("total_max_s","total_s",max),
                                    ("setup_median_s","setup_s",median),
                                    ("advance_median_s","advance_s",median)]:
            x = func(float(v[source]) for v in rep)
            require(math.isclose(x, float(r[label]), rel_tol=1e-12), (key, label, x))
        if mechanics is not None:
            mechanics.append(dict(mesh_n=n, lam=lam, variant=key[0], steps=key[1],
                                  cn_mechanical_median_s=median(float(v["cn_mechanical_s"]) for v in rep)))
        result[key] = (dofs, float(r["m_L2"]))
        require(all(abs(float(v["m_L2"]) - result[key][1]) <= 1e-12 for v in rep), key)
    require(set(result) == set(groups), folder)
    return result


def check_group(data, n, lam, mechanics=None):
    measured = timings(data, n, lam, mechanics)
    if n != 2:
        for key, (dofs, value) in timings(REF, n, lam).items():
            k, x = measured[key]
            require(k == dofs and math.isclose(x, value, rel_tol=1e-5, abs_tol=1e-12),
                    (n, lam, key, "magnetization", x, value))
    return len(measured)


def verify(data, quick):
    report = check_scan(data, 2 if quick else 16)
    mechanics = []
    points = sum(check_group(data, n, lam, mechanics) for n, lam in ([(2,1)] if quick else CASES))
    return dict(report, timing_points=points, repeats_per_point=1 if quick else 3,
                mechanical_timings=mechanics, elapsed_times_compared_across_machines=False, status="pass")


def calculate(data, quick, resume):
    require(not data.is_relative_to(REF.parent), data)
    require(resume or not data.exists() or not any(data.iterdir()), data)
    data.mkdir(parents=True, exist_ok=True)
    mesh = 2 if quick else 16
    scan_file = data / f"comparison_n{mesh}.txt"
    pending = []
    for n, lam in ([(2,1)] if quick else CASES):
        folder = data / "work_precision" / f"n{n}" / f"lambda{lam}"
        require(folder.resolve().is_relative_to(data), folder)
        if resume and (folder / "summary.csv").exists():
            check_group(data, n, lam)
            print(f"Retained verified group n={n}, lambda={lam}", flush=True)
            continue
        meta = folder / "metadata.json"
        require(meta.is_file() or not (folder / "timings.csv").exists(), meta)
        pending.append((n, lam, ["--resume"] if resume and meta.exists() else []))
    if resume and scan_file.exists():
        check_scan(data, mesh)
        print("Retained verified scan", flush=True)
    else:
        execute("comparison.py", "--mesh", mesh, "--output", scan_file)
    for n, lam, extra in pending:
        execute("work_precision.py", "--mesh", n, "--lambda", lam,
                "--output-dir", data / "work_precision", *extra)


def execute(script, *args):
    subprocess.run(["mpiexec", "-n", "2", "-bind-to", "core", sys.executable,
                    "-B", "-u", "-m", "mpi4py", str(HERE / script), *map(str,args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["quick","full","plot","verify"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    quick = args.action == "quick"
    require(not output.is_relative_to(REF.parent), output)
    output.mkdir(parents=True, exist_ok=True)
    if args.action in ("quick", "full"):
        calculate(data, quick, resume=not quick and os.getenv("REPRO_RESUME") == "1")
    if args.action == "plot":
        import plot
        import plot_work_precision
        plot.main(data / "comparison_n16.txt", output)
        plot_work_precision.main(data / "work_precision", output)
    if args.action == "verify" or quick:
        report = output / "verification.json"
        try:
            results = verify(data, quick)
        except Exception as exc:
            report.write_text(json.dumps({"status":"fail","error":str(exc)}), encoding="utf-8")
            raise
        report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(results)


if __name__ == "__main__":
    main()
