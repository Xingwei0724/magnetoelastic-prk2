"""PRK2 energy records for time-step changes and a long run on one fixed mesh."""
import gc
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
QUICK = os.environ["REPRO_ENERGY_MODE"] == "quick"
DATA = Path(os.environ["REPRO_ENERGY_DATA"])

from dolfinx import mesh
from mpi4py import MPI
import initial_data as data
from prk2 import solve, write_txt_results

MAGNETIC_OPTIONS = {
    "ksp_type": "preonly", "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps", "ksp_error_if_not_converged": True,
}
ELASTICITY_OPTIONS = MAGNETIC_OPTIONS.copy()

# Run parameters
n = 2 if QUICK else 8
TIME_STEPS = [2, 4] if QUICK else [2, 4, 8, 16]
T = 2.0
LONG_DT = 0.5
LONG_TIMES = [3.0] if QUICK else [50.0]
QUADRATURE_DEGREE = 6
OUTPUT_DIRECTORY = DATA / "energy_boundedness"


def main():
    data.check_initial_data()
    results = []
    for num_steps in TIME_STEPS:
        domain = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, cell_type=mesh.CellType.hexahedron)
        result = solve(domain, T, num_steps, quadrature_degree=QUADRATURE_DEGREE,
                       magnetic_options=MAGNETIC_OPTIONS, elasticity_options=ELASTICITY_OPTIONS)
        result["summary"]["study"] = "time_step"
        results.append(result)
        if MPI.COMM_WORLD.rank == 0:
            s = result["summary"]
            print(f"time step: n={n}, Nt={num_steps}, dt/h={s['dt_over_h']:g}, "
                  f"Emax/E0={s['total_max']/s['total_initial']:.12e}, "
                  f"max |R|={s['max_total_residual']:.3e}", flush=True)
        del domain
        gc.collect()
    for final_time in LONG_TIMES:
        num_steps = int(round(final_time / LONG_DT))
        if abs(num_steps * LONG_DT - final_time) > 1e-12:
            raise ValueError("LONG_TIMES must be integer multiples of LONG_DT")
        domain = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, cell_type=mesh.CellType.hexahedron)
        result = solve(domain, final_time, num_steps, quadrature_degree=QUADRATURE_DEGREE,
                       magnetic_options=MAGNETIC_OPTIONS, elasticity_options=ELASTICITY_OPTIONS)
        result["summary"]["study"] = "long_time"
        results.append(result)
        if MPI.COMM_WORLD.rank == 0:
            print(f"long time: n={n}, T={final_time:g}, dt={LONG_DT:g}, "
                  f"E(T)={result['summary']['total_final']:.12e}", flush=True)
        del domain
        gc.collect()
    write_txt_results(OUTPUT_DIRECTORY, "energy_boundedness", results)


if __name__ == "__main__":
    main()
