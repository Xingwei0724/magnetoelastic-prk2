"""Run one fixed-grid work–precision comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys

from mechanics_measurement import COMM, PETSc, case, cube, engine, measure

from timing_records import atomic_output, read_checkpoint, save_rows, validate_trial

import basix
import dolfinx
import mpi4py
import ufl


RUN = Path(__file__).resolve().parent
OUTPUT = Path.cwd() / "results/work_precision"
STEPS = (5, 10, 20, 40)
BACKENDS = ("hu", "q2_zero_lift")
REPEATS = 3


def main():
    global REPEATS, STEPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=int, choices=(2, 8, 16), required=True)
    parser.add_argument("--lambda", dest="lam", type=float, choices=(1.0, 10.0), required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="root for the timing runs")
    parser.add_argument("--resume", action="store_true", help="append missing timing repeats to an existing case")
    args = parser.parse_args()
    n, lam = args.mesh, args.lam
    if n == 2:
        REPEATS, STEPS = 1, (2,)
    output = args.output_dir.resolve() / f"n{n}" / f"lambda{lam:g}"
    assert COMM.size == 2 and case.mu == 1.0 and case.T == 0.02
    PETSc.Log.begin()
    affinity = COMM.gather(sorted(os.sched_getaffinity(0)), root=0)
    checkpoint = []
    if COMM.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        root = RUN.parents[1]
        hu = root / "src/elements"
        sources = (Path(__file__), RUN / "timing_records.py", RUN / "mechanics_measurement.py", Path(case.__file__),
                   Path(case.exact_data.__file__), Path(engine.__file__),
                   hu / "hu_k2_cuboid.py", hu / "hu_k2_cuboid_hand_layout.py")
        metadata = {
            "mesh_n": n, "T": case.T, "steps": STEPS, "repeats": REPEATS,
            "lambda": lam, "mu": case.mu, "eta": case.eta, "kappa": case.kappa,
            "quadrature_degree": case.QUADRATURE_DEGREE, "rank_affinity": affinity,
            "elasticity_options": case.ELASTICITY_OPTIONS, "magnetic_options": case.MAGNETIC_OPTIONS,
            "versions": {"python": sys.version.split()[0], "dolfinx": dolfinx.__version__,
                         "basix": basix.__version__, "mpi4py": mpi4py.__version__,
                         "ufl": ufl.__version__, "petsc": PETSc.Sys.getVersion()},
            "hashes": {str(path.resolve().relative_to(root)):
                       hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        }
        print(json.dumps(metadata), flush=True)
        if (output / "summary.csv").exists():
            raise FileExistsError(output / "summary.csv")
        if args.resume:
            checkpoint = read_checkpoint(output, metadata)
            print(f"Retained {len(checkpoint)} saved timings", flush=True)
        else:
            if (output / "timings.csv").exists():
                raise FileExistsError(output / "timings.csv")
            if (output / "metadata.json").exists():
                raise FileExistsError(output / "metadata.json")
            with atomic_output(output / "metadata.json") as stream:
                json.dump(metadata, stream, indent=2)
                stream.write("\n")
    saved_rows = COMM.bcast(checkpoint, root=0)
    records = {(backend, steps): [] for backend in BACKENDS for steps in STEPS}
    finished = set()
    for row in saved_rows:
        point = row["variant"], row["steps"], row["repeat"]
        if point in finished:
            raise ValueError(f"Duplicate saved timing for {point}")
        finished.add(point)
        records[point[:2]].append(row)

    domain = cube(n)
    for backend in BACKENDS:
        if COMM.rank == 0:
            print(f"warm start lambda={lam:g} {backend}", flush=True)
        row, _ = measure(domain, backend, 2, "warm_" + backend, lam=lam, audit=True)
        if COMM.rank == 0:
            print(f"warm done lambda={lam:g} {backend} total={row['total_s']:.4f}s", flush=True)

    for repeat in range(REPEATS):
        offset = repeat % len(STEPS)
        for index, steps in enumerate(STEPS[offset:] + STEPS[:offset]):
            order = BACKENDS if (index + repeat) % 2 == 0 else BACKENDS[::-1]
            for backend in order:
                if (backend, steps, repeat + 1) in finished:
                    continue
                label = f"{backend}_{steps}_{repeat + 1}"
                measured, _ = measure(domain, backend, steps, label, lam=lam)
                row = {"repeat": repeat + 1, "mesh_n": n, "lambda": lam, "dt": case.T / steps, **measured}
                runs = records[backend, steps]
                if runs and abs(row["m_L2"] - runs[0]["m_L2"]) > 1.0e-12:
                    raise AssertionError("Repeated runs produced different magnetization errors")
                runs.append(row)
                if COMM.rank == 0:
                    validate_trial(row, n, lam)
                    saved_rows.append(row)
                    save_rows(output / "timings.csv", saved_rows)
                    print(f"{backend:12s} N_t={steps:2d} repeat={repeat + 1} "
                          f"error={row['m_L2']:.8e} total={row['total_s']:.4f}s", flush=True)

    if COMM.rank == 0:
        summary = []
        for (backend, steps), runs in records.items():
            assert len(runs) == REPEATS
            times = [r["total_s"] for r in runs]
            summary.append({
                "variant": backend, "mesh_n": n, "lambda": lam, "steps": steps, "dt": case.T / steps,
                "repeats": len(runs), "elastic_dofs": runs[0]["elastic_dofs"],
                "m_L2": median(r["m_L2"] for r in runs), "total_median_s": median(times),
                "total_min_s": min(times), "total_max_s": max(times),
                "setup_median_s": median(r["setup_s"] for r in runs),
                "advance_median_s": median(r["advance_s"] for r in runs),
            })
        save_rows(output / "summary.csv", summary)


if __name__ == "__main__":
    main()
