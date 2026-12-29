"""Configure and run the Hu/Q2 mechanical comparison; write one TXT result file."""
import argparse
from timing_records import atomic_output
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import hashlib

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

import exact_data

CONVERGENCE = Path(__file__).resolve().parents[2] / "src/solvers/cuboid"
sys.path.append(str(CONVERGENCE))
from prk2_optimized import PRK2Solver

# Parameters for Figure 3.
METHODS = ["hu", "q2"]             # Compare Hu mixed and continuous Q2 displacement mechanics.
N = 16
lambda_values = [1.0, 1.0e2, 1.0e4, 1.0e6]
shear_amplitudes = [1.0]
T = 0.02
num_steps = 10
QUADRATURE_DEGREE = 12
A_ex = 1.0
alpha = 1.0
mu = 1.0
kappa = 0.15
eta = 1.0
omega = 1.0
OUTPUT = Path.cwd() / "results/lambda_scan/comparison.txt"

MAGNETIC_OPTIONS = {
    "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_icntl_14": 200, "ksp_error_if_not_converged": True,
}
ELASTICITY_OPTIONS = MAGNETIC_OPTIONS.copy()


def magnetostrain(m):
    return kappa * (ufl.outer(m, m) - ufl.inner(m, m)*ufl.Identity(3)/3)


def make_model(lam, shear_amplitude=1.0):
    def compliance(sigma):
        return exact_data.deviatoric(sigma)/(2*mu) + ufl.tr(sigma)*ufl.Identity(3)/(3*(2*mu+3*lam))
    return SimpleNamespace(A_ex=A_ex, alpha=alpha, mu=mu, lam=float(lam),
                           kappa=kappa, eta=eta, omega=omega, shear_amplitude=shear_amplitude,
                           m0=exact_data.m0,
                           magnetostrain=magnetostrain, compliance=compliance)


def scalar(expression, measure, comm):
    return float(comm.allreduce(fem.assemble_scalar(fem.form(expression*measure)), MPI.SUM))


def errors(result, exact):
    domain = result["V"].mesh
    comm, dx = domain.comm, result["dx"]
    dS = ufl.Measure("dS", domain=domain,
                     metadata={"quadrature_degree": QUADRATURE_DEGREE})
    normal, diameter = ufl.FacetNormal(domain), ufl.CellDiameter(domain)
    sigma_error = result["sigma"] - exact["sigma"]
    pressure_error = ufl.tr(sigma_error)/3
    jump = ufl.jump(result["sigma"], normal)
    stress_torque_error = ufl.cross(
        exact["m"], 2*kappa*exact_data.deviatoric(sigma_error)*exact["m"])
    def norm(expression):
        return np.sqrt(max(0.0, scalar(ufl.inner(expression, expression), dx, comm)))
    owned = result["V"].dofmap.index_map.size_local * result["V"].dofmap.index_map_bs
    lengths = np.linalg.norm(result["m"].x.array[:owned].reshape(-1, 3), axis=1)
    unit_error = comm.allreduce(float(np.max(np.abs(lengths-1), initial=0)), MPI.MAX)
    if unit_error > 2e-12:
        raise AssertionError("Nodal unit-length constraint failed")
    return {
        "u_L2": norm(result["u"]-exact["u"]),
        "sigma_dev_L2": norm(exact_data.deviatoric(sigma_error)),
        "pressure_L2": norm(pressure_error),
        "m_L2": norm(result["m"]-exact["m"]),
        "stress_torque_L2": norm(stress_torque_error),
        "unit_error": unit_error,
        "traction_jump_weighted_L2": np.sqrt(max(0.0, scalar(
            ufl.avg(diameter)*ufl.inner(jump, jump), dS, comm))),
    }


def solve_case(domain, method, model):
    current_time = fem.Constant(domain, PETSc.ScalarType(0.0))
    endpoint_time = fem.Constant(domain, PETSc.ScalarType(0.0))
    current = exact_data.exact_fields(domain, current_time, model)
    endpoint = exact_data.exact_fields(domain, endpoint_time, model)
    def update_time(current_t, endpoint_t):
        current_time.value = PETSc.ScalarType(current_t)
        endpoint_time.value = PETSc.ScalarType(endpoint_t)
    with PRK2Solver(
        domain, quadrature_degree=QUADRATURE_DEGREE, model=model,
        elasticity_backend=method,
        magnetic_options=MAGNETIC_OPTIONS, elasticity_options=ELASTICITY_OPTIONS,
        initial_body_force=current["static_body_force"], initial_velocity=current["v"],
        body_force=0.5 * (current["body_force"] + endpoint["body_force"]),
        applied_field_first=endpoint["applied_field"],
        applied_field_second=current["applied_field"],
    ) as solver:
        result = solver.solve(T, num_steps, update_time=update_time)
        return errors(result, endpoint)


def write_results(rows, output):
    if MPI.COMM_WORLD.rank != 0:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = [Path(exact_data.__file__), Path(__file__),
               Path(sys.modules[PRK2Solver.__module__].__file__)]
    with atomic_output(output) as stream:
        stream.write("# Q1/GLL magnetic fields; same PRK2 update; Hu or Q2 CN mechanics.\n")
        stream.write("# Absolute L2 errors for displacement, deviatoric stress, pressure and magnetization.\n")
        stream.write("# Additional diagnostics include stress-induced torque error and traction jump.\n")
        stream.write(f"# METHODS={METHODS}; N={N}; lambda_values={lambda_values}; T={T}; steps={num_steps}\n")
        stream.write(f"# A_ex={A_ex}; alpha={alpha}; mu={mu}; kappa={kappa}; eta={eta}; "
                     f"omega={omega}; quadrature_degree={QUADRATURE_DEGREE}; mpi_ranks={MPI.COMM_WORLD.size}\n")
        stream.write(f"# shear_amplitudes={shear_amplitudes}\n")
        for source in sources:
            stream.write(f"# SHA256 {source.name}: {hashlib.sha256(source.read_bytes()).hexdigest()}\n")
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        keys = list(rows[0])
        writer.writerow(keys)
        for row in rows:
            writer.writerow(f"{row[key]:.16e}" if isinstance(row[key], (float, np.floating))
                            else row[key] for key in keys)
    print(f"Wrote {output}", flush=True)


def main(output=OUTPUT):
    if output.exists():
        raise FileExistsError(output)
    if not METHODS or any(method not in ("hu", "q2") for method in METHODS):
        raise ValueError('METHODS must select "hu", "q2", or both')
    rows = []
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, N, N, N,
                                  cell_type=mesh.CellType.hexahedron)
    for amplitude in shear_amplitudes:
        for method in METHODS:
            for lam in lambda_values:
                model = make_model(lam, amplitude)
                measured = solve_case(domain, method, model)
                row = dict(backend=method, mesh_n=N, h=1/N, **{"lambda": float(lam)},
                           shear_amplitude=amplitude, kappa=kappa,
                           T=T, steps=num_steps, **measured)
                if not all(np.isfinite(value) for value in row.values()
                           if isinstance(value, (int, float, np.floating))):
                    raise AssertionError("Non-finite comparison metric")
                rows.append(row)
                if MPI.COMM_WORLD.rank == 0:
                    values = ", ".join(f"{key}={value:.6e}" for key, value in measured.items())
                    print(f"{method}, N={N}, lambda={lam:g}, shear={amplitude:g}: {values}", flush=True)
    write_results(rows, output)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=int, default=N, help="cells per direction (Figure 3: 16)")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="new path for the lambda-scan data")
    args = parser.parse_args()
    N = args.mesh
    main(args.output.resolve())
