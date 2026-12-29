"""Section 6.2. Rebuild Tables 4 and 5 or run the serial benchmarks."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
from benchmark import GRIDS, METHODS, STAGE_LABELS, STEPS, compute, schedule, verify_worker

REFERENCE = Path(__file__).resolve().parents[2] / "reference_data/02"
LIMITS = dict(max_original_residual=1e-10, max_original_backward_error=1e-10,
              max_unit_defect=1e-14)
FIELDS = ("delta_m", "delta_H", "delta_k")
FIELD_LIMITS = {"direct": (1e-12, 1e-10, 1e-10), "iterative": (1e-10, 1e-8, 1e-8)}
ENERGY_ATOL = 1e-10


def load(data):
    return json.loads((data / "records.json").read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identity(r):
    return r["n"], r["method"], r["solver"], r["repeat"]


def check_launches(data, records, quick):
    launches = json.loads((data / "launches.json").read_text(encoding="utf-8"))
    expected = list(schedule(quick))
    check(len(launches) == len(expected), "Incomplete solver launch history")
    offset = 0
    for entry, (group, cases) in zip(launches, expected):
        offset = verify_worker(data, entry, group, cases, launches[0]["cpu"], records, offset)
    check(offset == len(records), "Unexpected records after the last worker")
    return dict(workers=len(launches), cpu=launches[0]["cpu"],
                warmup_workers=sum(entry["warmup"] for entry in launches))


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def check_records(records, quick, reference, *, partial=False, computed=False):
    grids = (4,) if quick else GRIDS
    repeats = (1,) if quick else (1, 2, 3)
    keys = {(n, method, solver, rep)
            for n in grids for method in METHODS for rep in repeats
            for solver in (("direct", "none", "ilu") if n == grids[-1] else ("direct",))}
    observed = set(map(identity, records))
    check(len(records) == len(observed) and (observed <= keys if partial else observed == keys),
          f"Expected {len(keys)} distinct cases on grids {grids} with repeats {repeats}")
    baseline = {identity(row): row for row in reference}
    maxima = {"direct": {}, "iterative": {}}
    stops, changes = [], []
    energy_error = 0.
    for row in records:
        key = identity(row)
        n, method, backend, repeat = key
        size = int(method[0]) * (n + 1)**3
        check(type(n) is int and type(repeat) is int and row["system_dofs"] == size,
              f"{key} incorrect grid, repeat or system dimension")
        if row["status"] == "stopped":
            stop = row["stop"]
            check(backend == "none" and method == "6N" and stop["ksp_reason"] == -5
                  and stop["reason"] == "-5" and stop["vartheta"] == 1
                  and (stop["step"], stop["stage"]) == (1, "startup")
                  and stop["completed_stages"] == 0 and type(stop["iterations"]) is int
                  and type(stop["total_iterations"]) is int
                  and 0 < stop["iterations"] == stop["total_iterations"] <= 20000
                  and positive(stop["rhs_relative_residual"]) and positive(stop["gmres_seconds"])
                  and positive(stop["ksp_setup_seconds"]) and positive(row["elapsed_to_stop_s"])
                  and stop["gmres_seconds"] + stop["ksp_setup_seconds"] <= row["elapsed_to_stop_s"]
                  and not {"solve_seconds", "stages", "energy"}.intersection(row),
                  f"{key} unexpected stop {stop}")
            stops.append(dict(case=key, **stop))
            if not quick and stop["iterations"] != baseline[key]["stop"]["iterations"]:
                changes.append(dict(case=key, observed=stop["iterations"],
                                    archived=baseline[key]["stop"]["iterations"]))
            continue
        check(row["status"] == "completed" and positive(row["solve_seconds"])
              and "stop" not in row and "elapsed_to_stop_s" not in row,
              f"{key} incomplete run")
        stages = row["stages"]
        check([(s["step"], s["stage"]) for s in stages] == STAGE_LABELS, f"{key} stage order")
        for s in stages:
            check(type(s["ksp_reason"]) is int and s["ksp_reason"] > 0
                  and s["system_dofs"] == size, f"{key} stage failure")
            check(s["residual_corrections"] == (2 if backend == "direct" else 0),
                  f"{key} unexpected residual correction count")
            check((s["factor_seconds"] == 0 if backend == "none" else positive(s["factor_seconds"])),
                  f"{key} invalid setup time")
            if backend == "direct":
                check("gmres_seconds" not in s and "krylov_iterations" not in s,
                      f"{key} unexpected GMRES statistics in a direct solve")
            else:
                check(positive(s["gmres_seconds"]) and type(s["krylov_iterations"]) is int and
                      0 < s["krylov_iterations"] <= (600 if backend == "ilu" else 20000),
                      f"{key} invalid GMRES statistics")
        subtotal = math.fsum(s["factor_seconds"] + s.get("gmres_seconds", 0.) for s in stages)
        check(subtotal <= row["solve_seconds"], f"{key} stage times exceed total solve time")
        group = "direct" if backend == "direct" else "iterative"
        for name, limit in {**LIMITS, **dict(zip(FIELDS, FIELD_LIMITS[group]))}.items():
            value = row[name]
            check(0 <= value <= limit, f"{key} {name}={value} outside [0,{limit}]")
            maxima[group][name] = max(value, maxima[group].get(name, 0.))
        if not quick and backend != "direct":
            other = baseline[key]
            iters = sum(s["krylov_iterations"] for s in stages)
            old = (sum(s["krylov_iterations"] for s in other["stages"])
                   if other["status"] == "completed" else "breakdown at startup")
            if iters != old:
                changes.append(dict(case=key, observed=iters, archived=old))
        if computed or "energy" in row or (backend, method, repeat) == ("direct", "6N", 1):
            energy = row["energy"]
            check(len(energy) == STEPS + 1 and all(0 < v < math.inf for v in energy)
                  and all(b <= a + 1e-13 for a, b in zip(energy, energy[1:])),
                  f"{key} invalid exchange energy history")
            if not quick:
                target = baseline[n, "6N", "direct", 1]["energy"]
                error = max(abs(a - b) for a, b in zip(energy, target))
                check(error <= ENERGY_ATOL, f"{key} unexpected exchange energy error {error}")
                energy_error = max(error, energy_error)
    return dict(status="pass", cases=len(records), profile="quick" if quick else "paper",
                maxima=maxima, limits=LIMITS, field_limits=dict(
                    (group, dict(zip(FIELDS, limits))) for group, limits in FIELD_LIMITS.items()),
                energy_atol=ENERGY_ATOL, max_energy_error=None if quick else energy_error,
                breakdowns=stops, iteration_changes=changes,
                timing="Descriptive only. Wall times and speedups are hardware dependent.")


def write_tables(records, output):
    def select(n, method, solver):
        return [r for r in records if identity(r)[:3] == (n, method, solver)]

    grids = sorted({r["n"] for r in records})
    with (output / "table_4.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["N_h", "formulation", "DoFs_per_stage", *FIELDS, "total_time_s", "speedup"])
        for n in grids:
            reference_time = median(r["solve_seconds"] for r in select(n, "6N", "direct"))
            for method in METHODS:
                rows = select(n, method, "direct")
                elapsed = median(r["solve_seconds"] for r in rows)
                diff = ([""]*3 if method == "6N" else [f"{max(r[k] for r in rows):.2e}" for k in FIELDS])
                writer.writerow([n, method, rows[0]["system_dofs"], *diff,
                                 f"{elapsed:.{4 if n <= 8 else 3 if n == 16 else 2}f}",
                                 f"{reference_time / elapsed:.2f}"])
    with (output / "table_5.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["formulation"] + [f"{pc}_{x}" for pc in ("none", "ilu0")
                                           for x in ("total_s", "gmres_s", "iterations")])
        for method in METHODS:
            row = [method]
            for backend in ("none", "ilu"):
                rows = select(grids[-1], method, backend)
                stopped = sum(r["status"] == "stopped" for r in rows)
                if stopped:
                    label = "Breakdown at startup"
                    if stopped < len(rows):
                        label += f" ({stopped}/{len(rows)} runs)"
                    row.extend([label, "", ""])
                else:
                    elapsed = median(r["solve_seconds"] for r in rows)
                    gmres = median(math.fsum(s["gmres_seconds"] for s in r["stages"]) for r in rows)
                    iters = median(sum(s["krylov_iterations"] for s in r["stages"]) for r in rows)
                    row.extend([f"{elapsed:.2f}", f"{gmres:.2f}", iters])
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("quick", "full", "verify", "plot"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    for path in (data, output):
        if path == REFERENCE and path == data and args.action in ("plot", "verify") and data != output:
            continue
        check(not path.is_relative_to(REFERENCE.parent), "Reference data are read-only")
    output.mkdir(exist_ok=True, parents=True)
    try:
        if args.action in ("quick", "full"):
            data.mkdir(exist_ok=True, parents=True)
            resume = os.environ.get("REPRO_RESUME") == "1" and args.action == "full"
            check(resume or not any(data.iterdir()), "Choose a fresh directory for the solver results")
            quick = args.action == "quick"
            archive = [] if quick else load(REFERENCE)

            def validate(rows):
                check_records(rows, quick, archive, partial=True, computed=True)

            compute(data, quick=quick, resume=resume, validate=validate)
        records = load(data)
        quick = args.action == "quick" or (args.action == "plot" and {r["n"] for r in records} == {4})
        info = check_records(records, quick, [] if quick else load(REFERENCE), computed=data != REFERENCE)
        info["source"] = "archive" if data == REFERENCE else "computed"
        if data != REFERENCE and args.action != "plot":
            info["launches"] = check_launches(data, records, quick)
        if args.action != "verify":
            write_tables(records, output)
        if args.action != "plot":
            (output / "verification.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"Section 6.2 {args.action} passed for {info['cases']} cases")
    except Exception as exc:
        if args.action != "plot":
            (output / "verification.json").write_text(json.dumps(dict(status="fail", error=str(exc)),
                                                                  indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
