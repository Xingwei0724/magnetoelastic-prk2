"""Run one convergence study in a fresh Python process for one mesh family."""
import csv
import gc
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from parameters import FIXED_N, FIXED_STEPS, OPTIONS, RANKS, SPACE_LEVELS, T, TIME_LEVELS


def main(family, study, mode, filename):
    config = OPTIONS[family, study]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/solvers" / family))
    from dolfinx import mesh
    from mpi4py import MPI
    import numpy as np
    from petsc4py import PETSc
    from prk2_optimized import PRK2Solver, solve, space_self_errors, time_self_errors

    quick = mode == "quick"
    comm = MPI.COMM_WORLD
    ranks = 1 if quick else RANKS[f"{family}_{study}"]
    if comm.size != ranks:
        raise RuntimeError(f"Expected {ranks} MPI ranks for {family} {study}, got {comm.size}")
    cell = mesh.CellType.hexahedron if family == "cuboid" else mesh.CellType.tetrahedron
    options = dict(quadrature_degree=config["QUADRATURE_DEGREE"],
                   magnetic_options=config["MAGNETIC_OPTIONS"],
                   elasticity_options=config["ELASTICITY_OPTIONS"])
    rows = []
    fields = ("m_L2", "m_H1", "sigma_L2", "u_L2")
    previous = None

    def observe(level, result):
        nonlocal previous
        # Check unit length on the accepted magnetic fields at every stored time.
        defect = max(np.max(abs(np.linalg.norm(m.x.array.reshape(-1, 3), axis=1) - 1.), initial=0.)
                     for m in result["history"])
        if not comm.allreduce(bool(defect < 1e-12), op=MPI.LAND):
            raise ValueError("A nodal magnetization has lost unit length")
        if previous is not None:
            errors = (space_self_errors if study == "space" else time_self_errors)(previous, result)
            coarse = previous["mesh_n" if study == "space" else "num_steps"]
            row = dict(coarse=coarse, fine=level, **{k: float(errors[k]) for k in fields})
            rows.append(row)
            if comm.rank == 0:
                print(f"{family} {study} {row}", flush=True)
        previous = result

    try:
        if study == "space":
            for n in ([2, 4] if quick else SPACE_LEVELS):
                domain = mesh.create_unit_cube(comm, n, n, n, cell_type=cell)
                result = solve(domain, T, 2 if quick else FIXED_STEPS, compact_output=True, **options)
                result["mesh_n"] = n
                gc.collect()
                PETSc.garbage_cleanup(comm)
                observe(n, result)
        else:
            n = 2 if quick else FIXED_N
            domain = mesh.create_unit_cube(comm, n, n, n, cell_type=cell)
            with PRK2Solver(domain, **options) as solver:
                for steps in ([2, 4] if quick else TIME_LEVELS):
                    observe(steps, solver.solve(T, steps))
        if comm.rank == 0:
            with Path(filename).open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["coarse", "fine", *fields])
                writer.writeheader()
                writer.writerows(rows)
    finally:
        gc.collect()
        PETSc.garbage_cleanup(comm)


if __name__ == "__main__":
    main(*sys.argv[1:])
