"""Compare exchange energy for PRK2 and projected BDF2 at kappa=0."""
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
import prk2
import bdf2

MAGNETIC_OPTIONS = {
    "ksp_type": "preonly", "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps", "ksp_error_if_not_converged": True,
}
ELASTICITY_OPTIONS = MAGNETIC_OPTIONS.copy()

# Run parameters
n = 2 if QUICK else 8
T = 3.0
num_steps = 6
QUADRATURE_DEGREE = 6
RESULT_NAME = "prk2_bdf2_exchange"
OUTPUT_DIRECTORY = DATA / RESULT_NAME


def main():
    original_kappa = data.kappa
    data.kappa = 0.0
    try:
        data.check_initial_data()
        results = []
        for method in (prk2, bdf2):
            domain = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, cell_type=mesh.CellType.hexahedron)
            result = method.solve(domain, T, num_steps, quadrature_degree=QUADRATURE_DEGREE,
                                  magnetic_options=MAGNETIC_OPTIONS, elasticity_options=ELASTICITY_OPTIONS)
            results.append(result)
            if MPI.COMM_WORLD.rank == 0:
                s = result["summary"]
                print(f"{s['method']}: n={n}, Nt={num_steps}, dt/h={s['dt_over_h']:g}, "
                      f"kappa={s['kappa']:g}, positive dE_ex={s['positive_exchange_increments']}, "
                      f"max |R|={s['max_total_residual']:.3e}", flush=True)
            del domain
            gc.collect()
        prk2.write_txt_results(OUTPUT_DIRECTORY, RESULT_NAME, results)
    finally:
        data.kappa = original_kappa


if __name__ == "__main__":
    main()
