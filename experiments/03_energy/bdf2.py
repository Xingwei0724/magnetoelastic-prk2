"""Projected BDF2 with CN mechanics for the unforced Q1/GLL--Hu problem."""
import time

from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from petsc4py import PETSc
import ufl

import initial_data as data
from prk2 import (
    PRK2Solver, normalize, stress_tensor, scalar, gradient_square, copy_field,
    correct_solution, advance_mechanics, initial_record, record_step, summarize,
)


def solve(domain, T, num_steps, quadrature_degree=6, *, magnetic_options, elasticity_options):
    """Use one projected backward-Euler start, then the stated BDF2 equations."""
    if T <= 0 or num_steps < 1 or int(num_steps) != num_steps:
        raise ValueError("T must be positive and num_steps must be a positive integer")
    started = time.perf_counter()
    comm = domain.comm
    dt = T / num_steps
    # Reuse the convergence spaces, mechanics block and backward Euler startup.
    with PRK2Solver(domain, quadrature_degree=quadrature_degree,
                    magnetic_options=magnetic_options, elasticity_options=elasticity_options) as solver:
        solver.dt.value = PETSc.ScalarType(dt)
        m_n, m_previous = solver.m_n, solver.m_previous
        m_hat, m_raw, m_accepted = solver.m_hat, solver.m_raw, solver.m_accepted
        elastic_state, previous_state = solver.elastic_state, solver.previous_state
        m_first = solver.m_first
        mixed_bdf = solver.magnetic.outputs[1]
        m_bdf, H_bdf = mixed_bdf.sub(0), mixed_bdf.sub(1)
        H_first = solver.magnetic.outputs[0].sub(1)
        components = ufl.split(elastic_state)
        sigma_n, velocity_n = stress_tensor(components), components[6]
        sigma_previous = stress_tensor(ufl.split(previous_state))
        sigma_hat = 2 * sigma_n - sigma_previous
        dx = solver.dx
        dx_mass = ufl.Measure("dx", domain=domain,
                              metadata={"quadrature_rule": "GLL", "quadrature_degree": 1})
        trial_m, trial_h = ufl.TrialFunctions(solver.W)
        test_m, test_h = ufl.TestFunctions(solver.W)
        a_bdf = (
            3 / (2 * dt) * ufl.inner(trial_m, test_m) * dx_mass
            + ufl.inner(ufl.cross(m_hat, trial_h), test_m) * dx_mass
            + data.alpha * ufl.inner(ufl.cross(m_hat, ufl.cross(m_hat, trial_h)), test_m) * dx_mass
            + ufl.inner(trial_h, test_h) * dx_mass
            + data.A_ex * ufl.inner(ufl.grad(trial_m), ufl.grad(test_h)) * dx_mass)
        L_bdf = (
            ufl.inner(4 * m_n - m_previous, test_m) / (2 * dt) * dx_mass
            + ufl.inner(sigma_hat, data.derivative_magnetostrain(m_hat, test_h)) * dx)
        bdf = LinearProblem(a_bdf, L_bdf, u=mixed_bdf,
                             petsc_options=magnetic_options.copy(), petsc_options_prefix="energy_bdf_")
        copy_field(m_previous, m_n)
        copy_field(m_accepted, m_n)
        copy_field(previous_state, elastic_state)
        history = [initial_record(m_n, sigma_n, velocity_n, dx, dx_mass, comm)]

        for step in range(num_steps):
            memory = 0.0
            if step == 0:
                copy_field(m_hat, m_n)
                solver.magnetic.solve(0)
                residual = correct_solution(solver.magnetic, solver.magnetic.outputs[0])
                m_raw.interpolate(m_first)
                stage = 0.5 * data.A_ex * gradient_square(m_first - m_n, dx_mass, comm)
                damping = data.alpha * dt * scalar(
                    ufl.inner(ufl.cross(m_n, H_first), ufl.cross(m_n, H_first)), dx_mass, comm)
                work = scalar(ufl.inner(sigma_n, data.derivative_magnetostrain(
                    m_n, m_first - m_n)), dx, comm)
            else:
                m_hat.x.array[:] = 2 * m_n.x.array - m_previous.x.array
                normalize(m_hat)
                bdf.solve()
                residual = correct_solution(bdf, mixed_bdf)
                m_raw.interpolate(m_bdf)
                stage = 0.25 * data.A_ex * gradient_square(m_bdf - 2 * m_n + m_previous, dx_mass, comm)
                damping = data.alpha * dt * scalar(
                    ufl.inner(ufl.cross(m_hat, H_bdf), ufl.cross(m_hat, H_bdf)), dx_mass, comm)
                work = 0.5 * scalar(ufl.inner(sigma_hat, data.derivative_magnetostrain(
                    m_hat, 3 * m_bdf - 4 * m_n + m_previous)), dx, comm)
                # The two-level memory term in the auxiliary exchange energy can have either sign.
                memory = 0.25 * data.A_ex * (
                    gradient_square(2 * m_bdf - m_n, dx_mass, comm)
                    - gradient_square(m_bdf, dx_mass, comm)
                    - gradient_square(2 * m_n - m_previous, dx_mass, comm)
                    + gradient_square(m_n, dx_mass, comm))
            m_raw.x.scatter_forward()
            copy_field(m_accepted, m_raw)
            normalize(m_accepted)
            residual = max(residual, advance_mechanics(solver))
            record_step(history, m_accepted, m_n, m_raw, sigma_n, sigma_previous, velocity_n,
                        dx, dx_mass, dt, stage, damping, work, memory, residual,
                        "startup" if step == 0 else "BDF2")
            copy_field(m_previous, m_n)
            copy_field(m_n, m_accepted)

        summary = summarize(history, "BDF2", domain, T, num_steps, quadrature_degree)
        summary["wall_seconds"] = comm.allreduce(time.perf_counter() - started, MPI.MAX)
        bdf = None
        return {"history": history, "summary": summary}
