"""PRK2 energy and stress records as the first Lame parameter increases."""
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
T = 0.05 if QUICK else 2.0
num_steps = 2 if QUICK else 80
A_EX = 0.02
MU = 10.0
KAPPA = 0.5
LAMBDAS = [1.0, 1e6] if QUICK else [1.0, 1e2, 1e4, 1e6]
QUADRATURE_DEGREE = 6
OUTPUT_DIRECTORY = DATA / "lambda_consistency"


def main():
    data.check_initial_data()
    results = []
    original_parameters = data.A_ex, data.mu, data.kappa, data.lam
    data.A_ex, data.mu, data.kappa = A_EX, MU, KAPPA
    try:
        for value in LAMBDAS:
            data.lam = value
            domain = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, cell_type=mesh.CellType.hexahedron)
            result = solve(domain, T, num_steps, quadrature_degree=QUADRATURE_DEGREE,
                           magnetic_options=MAGNETIC_OPTIONS, elasticity_options=ELASTICITY_OPTIONS)
            results.append(result)
            if MPI.COMM_WORLD.rank == 0:
                s = result["summary"]
                print(f"lambda={value:g}, E0={s['total_initial']:.12e}, "
                      f"E(T)={s['total_final']:.12e}, damping={s['cumulative_damping']:.12e}", flush=True)
            del domain
            gc.collect()
        write_txt_results(OUTPUT_DIRECTORY, "lambda_consistency", results)
    finally:
        data.A_ex, data.mu, data.kappa, data.lam = original_parameters


if __name__ == "__main__":
    main()
