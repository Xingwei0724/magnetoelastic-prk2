"""Coupled PRK2-CN energy records, reusing the convergence solver's operators."""
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import hashlib
import time

from dolfinx import fem
from dolfinx.fem.petsc import assign
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

import initial_data as data

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "elements"))
sys.path.insert(0, str(ROOT / "src" / "solvers" / "cuboid"))
import prk2_optimized as convergence
from prk2_optimized import PRK2Solver, normalize, stress_tensor

# The convergence solver must use the initial data from this experiment.
if convergence.data is not data:
    raise ImportError("Run the energy tests in a fresh process from experiments/03_energy")


def scalar(expression, measure, comm):
    return float(comm.allreduce(fem.assemble_scalar(fem.form(expression * measure)), MPI.SUM))


def gradient_square(m, dx_mass, comm):
    return scalar(ufl.inner(ufl.grad(m), ufl.grad(m)), dx_mass, comm)


def energies(m, sigma, v, dx, dx_mass, comm):
    exchange = 0.5 * data.A_ex * gradient_square(m, dx_mass, comm)
    elastic = 0.5 * scalar(ufl.inner(data.compliance(sigma), sigma), dx, comm)
    kinetic = 0.5 * data.eta * scalar(ufl.inner(v, v), dx, comm)
    return exchange, elastic, kinetic


def nodal_errors(m):
    V = m.function_space
    owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    lengths = np.linalg.norm(m.x.array[:owned].reshape(-1, 3), axis=1)
    comm = V.mesh.comm
    minimum = comm.allreduce(float(np.min(lengths, initial=np.inf)), MPI.MIN)
    error = comm.allreduce(float(np.max(np.abs(lengths - 1), initial=0)), MPI.MAX)
    return minimum, error


def copy_field(target, source):
    target.x.array[:] = source.x.array
    target.x.scatter_forward()


def correct_solution(problem, output):
    """Apply two residual corrections using the existing LU factors."""
    residual, correction = problem.b.duplicate(), problem.x.duplicate()
    try:
        for _ in range(2):
            problem.A.mult(problem.x, residual)
            residual.aypx(-1.0, problem.b)
            problem.solver.solve(residual, correction)
            problem.x.axpy(1.0, correction)
        problem.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        assign(problem.x, output)
        output.x.scatter_forward()
        problem.A.mult(problem.x, residual)
        residual.aypx(-1.0, problem.b)
        relative = residual.norm() / max(problem.b.norm(), 1e-30)
        if problem.solver.getConvergedReason() <= 0:
            raise RuntimeError("Linear solve failed")
        return relative
    finally:
        residual.destroy()
        correction.destroy()


def advance_mechanics(solver):
    """Advance CN using m_n and m_accepted, then recover the displacement."""
    copy_field(solver.previous_state, solver.elastic_state)
    solver.elasticity.solve()
    residual = correct_solution(solver.elasticity, solver.elastic_state)
    solver.displacement_increment.interpolate(solver.increment_expression)
    solver.u_h.x.array[:] += solver.displacement_increment.x.array
    solver.u_h.x.scatter_forward()
    return residual


def initial_record(m, sigma, v, dx, dx_mass, comm):
    exchange, elastic, kinetic = energies(m, sigma, v, dx, dx_mass, comm)
    return dict(step=0, time=0.0, phase="initial", exchange=exchange, elastic=elastic,
                kinetic=kinetic, total=exchange + elastic + kinetic,
                exchange_increment=0.0, elastic_increment=0.0, kinetic_increment=0.0,
                total_increment=0.0, projection_loss=0.0, stage_dissipation=0.0,
                damping=0.0, cumulative_damping=0.0, cumulative_velocity_term=0.0,
                magnetic_work=0.0, elastic_work=0.0, bdf_memory_increment=0.0,
                magnetic_residual=0.0, mechanical_residual=0.0, total_residual=0.0,
                unit_error=nodal_errors(m)[1], predictor_min_norm=1.0,
                q_trace_l2=np.sqrt(max(0.0, scalar(ufl.tr(data.magnetostrain(m))**2, dx, comm))),
                mean_trace_sigma=scalar(ufl.tr(sigma), dx, comm),
                stress_l2=np.sqrt(max(0.0, scalar(ufl.inner(sigma, sigma), dx, comm))),
                pressure_l2=np.sqrt(max(0.0, scalar((ufl.tr(sigma) / 3)**2, dx, comm))),
                linear_residual=None)


def record_step(history, m, m_old, raw, sigma, sigma_old, v, dx, dx_mass, dt,
                stage, damping, work, memory, linear_residual, phase):
    """Record independently assembled magnetic and mechanical balance terms."""
    comm = m.function_space.mesh.comm
    exchange, elastic, kinetic = energies(m, sigma, v, dx, dx_mass, comm)
    old = history[-1]
    dex, delastic = exchange - old["exchange"], elastic - old["elastic"]
    dkinetic = kinetic - old["kinetic"]
    total = exchange + elastic + kinetic
    dtotal = total - old["total"]
    projection = 0.5 * data.A_ex * gradient_square(raw, dx_mass, comm) - exchange
    elastic_work = -0.5 * scalar(
        ufl.inner(sigma + sigma_old, data.magnetostrain(m) - data.magnetostrain(m_old)), dx, comm)
    magnetic_velocity_term = data.alpha / (2 * (1 + data.alpha**2) * dt) * scalar(
        ufl.inner(m - m_old, m - m_old), dx_mass, comm)
    row = dict(
        step=len(history), time=len(history) * dt, phase=phase,
        exchange=exchange, elastic=elastic, kinetic=kinetic, total=total,
        exchange_increment=dex, elastic_increment=delastic, kinetic_increment=dkinetic,
        total_increment=dtotal,
        projection_loss=projection, stage_dissipation=stage, damping=damping,
        cumulative_damping=old["cumulative_damping"] + damping,
        cumulative_velocity_term=old["cumulative_velocity_term"] + magnetic_velocity_term,
        magnetic_work=work, elastic_work=elastic_work, bdf_memory_increment=memory,
        magnetic_residual=dex + projection + stage + damping + memory - work,
        mechanical_residual=delastic + dkinetic - elastic_work,
        total_residual=dtotal + projection + stage + damping + memory - work - elastic_work,
        unit_error=nodal_errors(m)[1], predictor_min_norm=nodal_errors(raw)[0],
        q_trace_l2=np.sqrt(max(0.0, scalar(ufl.tr(data.magnetostrain(m))**2, dx, comm))),
        mean_trace_sigma=scalar(ufl.tr(sigma), dx, comm),
        stress_l2=np.sqrt(max(0.0, scalar(ufl.inner(sigma, sigma), dx, comm))),
        pressure_l2=np.sqrt(max(0.0, scalar((ufl.tr(sigma) / 3)**2, dx, comm))),
        linear_residual=linear_residual)
    history.append(row)


def summarize(history, method, domain, T, num_steps, quadrature_degree):
    comm = domain.comm
    cells = domain.topology.index_map(3).size_global
    n = int(round(cells**(1 / 3)))
    dt = T / num_steps
    first, last = history[0], history[-1]
    threshold = 1e-12 * max(1.0, max(abs(row["total"]) for row in history))
    summary = dict(
        method=method, n=n, h=1 / n, T=T, num_steps=num_steps, dt=dt, dt_over_h=dt * n,
        A_ex=data.A_ex, alpha=data.alpha, mu=data.mu, lam=data.lam, kappa=data.kappa, eta=data.eta,
        theta_amplitude=data.theta_amplitude, mpi_ranks=comm.size,
        quadrature_degree=quadrature_degree,
        exchange_initial=first["exchange"], elastic_initial=first["elastic"],
        kinetic_initial=first["kinetic"], total_initial=first["total"],
        exchange_final=last["exchange"], elastic_final=last["elastic"],
        kinetic_final=last["kinetic"], total_final=last["total"],
        total_max=max(row["total"] for row in history),
        cumulative_damping=last["cumulative_damping"],
        cumulative_velocity_term=last["cumulative_velocity_term"],
        max_finite_sample_C_needed=max(0.0, max(
            (row["total"] + row["cumulative_velocity_term"] - first["total"]) / row["time"]
            for row in history[1:])),
        resolved_increment_threshold=threshold,
        positive_exchange_increments=sum(row["exchange_increment"] > threshold for row in history[1:]),
        positive_total_increments=sum(row["total_increment"] > threshold for row in history[1:]),
        max_exchange_increment=max(row["exchange_increment"] for row in history[1:]),
        max_total_increment=max(row["total_increment"] for row in history[1:]),
        max_magnetic_residual=max(abs(row["magnetic_residual"]) for row in history),
        max_mechanical_residual=max(abs(row["mechanical_residual"]) for row in history),
        max_total_residual=max(abs(row["total_residual"]) for row in history),
        max_linear_residual=max(row["linear_residual"] for row in history[1:]),
        max_unit_error=max(row["unit_error"] for row in history),
        min_predictor_norm=min(row["predictor_min_norm"] for row in history[1:]),
        max_q_trace_l2=max(row["q_trace_l2"] for row in history),
        max_mean_trace_sigma=max(abs(row["mean_trace_sigma"]) for row in history),
        max_stress_l2=max(row["stress_l2"] for row in history),
        max_pressure_l2=max(row["pressure_l2"] for row in history))
    if not all(np.isfinite(value) for row in history for value in row.values()
               if isinstance(value, (float, int))):
        raise AssertionError("Non-finite diagnostic")
    if max(summary[key] for key in ("max_magnetic_residual", "max_mechanical_residual",
                                    "max_total_residual")) > 2e-10:
        raise AssertionError("Energy balance did not close")
    if summary["max_linear_residual"] > 1e-8 or summary["max_unit_error"] > 2e-12:
        raise AssertionError("Linear residual or unit constraint failed")
    if summary["min_predictor_norm"] < 1 - 2e-10:
        raise AssertionError("Predictor length check failed")
    if min(row["projection_loss"] for row in history) < -2e-11:
        raise AssertionError("Projection contraction failed")
    volume = scalar(ufl.as_ufl(1), ufl.Measure("dx", domain=domain), comm)
    if first["elastic"] > 2 * data.mu * data.kappa**2 * volume / 3 + 1e-10:
        raise AssertionError("Initial static elastic energy bound failed")
    return summary


def write_txt_results(directory, name, results):
    """Write plain tab-separated TXT histories and one-row-per-case summaries."""
    if MPI.COMM_WORLD.rank != 0:
        return
    directory = Path(directory).resolve()
    if directory.is_relative_to(ROOT / "reference_data"):
        raise ValueError("Reference data are read-only")
    directory.mkdir(parents=True, exist_ok=True)
    unit, normal = data.check_initial_data()
    comments = [
        "Unit cube; natural magnetic Neumann; whole-boundary u=0; f=h_a=0.",
        "Q1/GLL magnetics; Hu k=2 stress-velocity CN; zero initial velocity.",
        "Projected backward-Euler magnetic startup; total = exchange + elastic + kinetic.",
        "theta0=a*cos(pi*x)*cos(pi*y)*cos(pi*z); m0=(cos(theta0),sin(theta0)/sqrt(2),sin(theta0)/sqrt(2)).",
        f"Initial callback checks: unit_error={unit:.16e}; normal_derivative={normal:.16e}.",
        "PRK2 magnetic_residual uses physical exchange energy; BDF2 includes its two-level memory term.",
        "linear_residual records the corrected time-step solves; the initial entry is blank.",
        "max_finite_sample_C_needed is an observed finite-trajectory diagnostic, not the theorem constant.",
        "Finite runs support the stated energy estimate; they do not prove unconditional stability.",
        f"PETSc {PETSc.Sys.getVersion()}; MPI ranks={MPI.COMM_WORLD.size}; "
        "each process uses one BLAS/OpenMP thread.",
    ]
    for source in (Path(data.__file__), Path(__file__), Path(__file__).with_name("bdf2.py"),
                   Path(convergence.__file__), Path(sys.argv[0]).resolve()):
        if source.is_file():
            comments.append(f"SHA256 {source.resolve().relative_to(ROOT).as_posix()}: {hashlib.sha256(source.read_bytes()).hexdigest()}")
    histories, summaries = [], []
    for case, result in enumerate(results, 1):
        summary = dict(case=case, **result["summary"])
        summaries.append(summary)
        parameters = {key: summary[key] for key in
                      ("case", "method", "n", "h", "T", "num_steps", "dt", "dt_over_h", "lam", "kappa", "eta")}
        histories.extend(dict(**parameters, **row) for row in result["history"])
    for suffix, rows in (("history", histories), ("summary", summaries)):
        path = directory / f"{name}_{suffix}.txt"
        with path.open("x", encoding="utf-8", newline="") as stream:
            for comment in comments:
                stream.write("# " + comment + "\n")
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            keys = list(rows[0])
            writer.writerow(keys)
            for row in rows:
                writer.writerow(f"{row[key]:.16e}" if isinstance(row[key], (float, np.floating))
                                else row[key] for key in keys)
        print(f"Wrote {path}", flush=True)


def solve(domain, T, num_steps, quadrature_degree=6, *, magnetic_options, elasticity_options):
    """Reuse the convergence stage operators and record coupled energy terms."""
    if T <= 0 or num_steps < 1 or int(num_steps) != num_steps:
        raise ValueError("T must be positive and num_steps must be a positive integer")
    started = time.perf_counter()
    comm = domain.comm
    dt = T / num_steps
    with PRK2Solver(domain, quadrature_degree=quadrature_degree,
                    magnetic_options=magnetic_options, elasticity_options=elasticity_options) as solver:
        solver.dt.value = PETSc.ScalarType(dt)
        m_n, m_previous = solver.m_n, solver.m_previous
        m_hat, m_first_projected = solver.m_hat, solver.m_first_projected
        m_raw, m_accepted = solver.m_raw, solver.m_accepted
        elastic_state, previous_state = solver.elastic_state, solver.previous_state
        m_first, m_second = solver.m_first, solver.m_second
        H_first, H_second = solver.magnetic.outputs[0].sub(1), solver.magnetic.outputs[1].sub(1)
        components = ufl.split(elastic_state)
        sigma_n, velocity_n = stress_tensor(components), components[6]
        sigma_previous = stress_tensor(ufl.split(previous_state))
        sigma_hat = 2 * sigma_n - sigma_previous
        dx = solver.dx
        dx_mass = ufl.Measure("dx", domain=domain,
                              metadata={"quadrature_rule": "GLL", "quadrature_degree": 1})
        # The convergence solver has already initialized m, sigma, u and v.
        copy_field(m_previous, m_n)
        copy_field(m_accepted, m_n)
        copy_field(previous_state, elastic_state)
        history = [initial_record(m_n, sigma_n, velocity_n, dx, dx_mass, comm)]

        for step in range(num_steps):
            if step == 0:
                copy_field(m_hat, m_n)
            else:
                m_hat.x.array[:] = 2 * m_n.x.array - m_previous.x.array
                normalize(m_hat)
            solver.magnetic.solve(0)
            residual = correct_solution(solver.magnetic, solver.magnetic.outputs[0])
            if step == 0:
                m_raw.interpolate(m_first)
                stage = 0.5 * data.A_ex * gradient_square(m_first - m_n, dx_mass, comm)
                damping = data.alpha * dt * scalar(
                    ufl.inner(ufl.cross(m_n, H_first), ufl.cross(m_n, H_first)), dx_mass, comm)
                work = scalar(ufl.inner(sigma_n, data.derivative_magnetostrain(
                    m_n, m_first - m_n)), dx, comm)
            else:
                m_first_projected.interpolate(m_first)
                normalize(m_first_projected)
                solver.magnetic.solve(1)
                residual = max(residual, correct_solution(solver.magnetic, solver.magnetic.outputs[1]))
                m_raw.interpolate(solver.combination)
                stage = 0.375 * data.A_ex * gradient_square(m_first - 2 * m_second + m_n, dx_mass, comm)
                damping = 0.5 * data.alpha * dt * scalar(
                    ufl.inner(ufl.cross(m_n, H_first), ufl.cross(m_n, H_first))
                    + ufl.inner(ufl.cross(m_first_projected, H_second),
                                ufl.cross(m_first_projected, H_second)), dx_mass, comm)
                work = scalar(
                    0.5 * ufl.inner(sigma_hat, data.derivative_magnetostrain(m_hat, m_first - m_n))
                    + ufl.inner(sigma_n, data.derivative_magnetostrain(m_n, m_second - m_n)), dx, comm)
            m_raw.x.scatter_forward()
            copy_field(m_accepted, m_raw)
            normalize(m_accepted)
            residual = max(residual, advance_mechanics(solver))
            record_step(history, m_accepted, m_n, m_raw, sigma_n, sigma_previous, velocity_n,
                        dx, dx_mass, dt, stage, damping, work, 0.0, residual,
                        "startup" if step == 0 else "PRK2")
            copy_field(m_previous, m_n)
            copy_field(m_n, m_accepted)

        summary = summarize(history, "PRK2", domain, T, num_steps, quadrature_degree)
        summary["wall_seconds"] = comm.allreduce(time.perf_counter() - started, MPI.MAX)
        return {"history": history, "summary": summary}
