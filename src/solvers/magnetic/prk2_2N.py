"""2N tangent-coordinate solver for the exchange-only LL equation.

Solve (5.13) for y and recover the stage derivative k = Q_perp @ y.
Q_perp is the tangent basis matrix Q in (5.12).
"""
import os
from functools import partial

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from mpi4py import MPI
import numpy as np
from petsc4py import PETSc

from prk2_common import solve as solve_prk2
from solver_utils import (
    cross_blocks, destroy, check_stage_equations, field_from_vector, finalize_stage_timings,
    global_max, assemble_nodal_block_diagonal, owned_nodal_values,
    recover_stage_effective_field, remove_exact_zeros, solve_mumps,
)

REALIZATION = '2N'


def solve_stage(V, M, K, mass, m0, xi, m_ex, vartheta, dt, alpha, A_ex, magnetic_options,
                *, reference_axis=None, linear_solver=None, profile_timings=False):
    """Solve one magnetic stage with the data in Table 1."""
    comm = V.mesh.comm
    started = MPI.Wtime()
    objects = []
    stats = {}
    try:
        g, Mm0 = M.createVecLeft(), M.createVecLeft()
        objects.extend((g, Mm0))
        g.set(0)
        if m_ex is not None:
            K.mult(m_ex.x.petsc_vec, g)
            g.scale(A_ex)
        Mm0.pointwiseMult(mass, m0.x.petsc_vec)
        xi_nodes = owned_nodal_values(xi)
        C = cross_blocks(xi_nodes)
        # A_xi = dt*A_ex*K + M*(alpha*I+C)/(1+alpha**2).
        alpha_I_C = assemble_nodal_block_diagonal(V, alpha*np.eye(3)[None, :, :]+C)
        M_alpha_I_C = alpha_I_C.copy()
        M_alpha_I_C.diagonalScale(L=mass)
        A_xi = K.copy()
        A_xi.scale(dt*A_ex)
        A_xi.axpy(1.0/(1+alpha**2), M_alpha_I_C,
                 structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        Km0, r = M.createVecLeft(), g.copy()
        K.mult(m0.x.petsc_vec, Km0)
        r.axpy(-vartheta*A_ex, Km0)
        objects.extend((alpha_I_C, M_alpha_I_C, A_xi, Km0, r))
        if profile_timings:
            basis_started = MPI.Wtime()
        axis = reference_axis
        if axis is None:
            axis = np.eye(3)[np.argmin(np.abs(xi_nodes), axis=1)]
        q1 = np.cross(xi_nodes, axis)
        cross_norm = np.linalg.norm(q1, axis=1)
        if profile_timings or reference_axis is not None:
            min_cross_norm = comm.allreduce(float(np.min(cross_norm, initial=np.inf)), MPI.MIN)
            if not np.isfinite(min_cross_norm) or min_cross_norm <= 1e-12:
                raise ValueError(f'The chosen tangent reference axis is degenerate (min cross norm {min_cross_norm})')
            stats['min_cross_norm'] = min_cross_norm
        q1 /= cross_norm[:, None]
        q2 = np.cross(xi_nodes, q1)
        Q_nodes = np.stack((q1, q2), axis=2)
        Q_perp = assemble_nodal_block_diagonal(V, Q_nodes)
        if profile_timings:
            stats['basis_seconds'] = MPI.Wtime() - basis_started
        A_xi_Q = A_xi.matMult(Q_perp)
        raw_A_T = Q_perp.transposeMatMult(A_xi_Q)
        A_T = remove_exact_zeros(raw_A_T)
        b = Q_perp.createVecRight()
        Q_perp.multTranspose(r, b)
        objects.extend((Q_perp, A_xi_Q, raw_A_T, A_T, b))
        stats['build_seconds'] = MPI.Wtime()-started
        if linear_solver is None:
            y, linear_statistics = solve_mumps(A_T, b, magnetic_options, 'four_2N_')
        else:
            y, linear_statistics = linear_solver(A_T, b, vartheta)
        objects.append(y)
        stats.update(linear_statistics)
        recovery_started = MPI.Wtime()
        k_vector = Q_perp.createVecLeft()
        Q_perp.mult(y, k_vector)
        m_vector = k_vector.copy()
        m_vector.scale(dt/vartheta)
        m_vector.axpy(1.0, m0.x.petsc_vec)
        H_vector = recover_stage_effective_field(M, K, mass, m_vector, g, vartheta, A_ex)
        objects.extend((k_vector, m_vector, H_vector))
        gram = np.einsum('nki,nkj->nij', Q_nodes, Q_nodes)
        stats['frame_orthogonality_error'] = global_max(comm, np.max(np.abs(gram-np.eye(2)), initial=0.))
        m = field_from_vector(V, m_vector, 'm_stage')
        H = field_from_vector(V, H_vector, 'H_stage')
        k = field_from_vector(V, k_vector, 'k_stage')
        stats['recovery_seconds'] = MPI.Wtime()-recovery_started
        if profile_timings:
            check_started = MPI.Wtime()
        stats.update(check_stage_equations(M, K, mass, m0, xi, m, H, k, g, dt, vartheta, alpha, A_ex))
        if profile_timings:
            stats['original_check_seconds'] = MPI.Wtime() - check_started
    finally:
        destroy(objects)
    return m, H, k, finalize_stage_timings(comm, stats, started)


def solve(domain, *, initial_magnetization, T, num_steps, alpha, A_ex, magnetic_options,
          reference_axis=None, linear_solver=None, profile_timings=False):
    """Bind this stage realization and forward the explicit solver inputs."""
    stage_solver = solve_stage
    if reference_axis is not None or linear_solver is not None or profile_timings:
        stage_solver = partial(solve_stage, reference_axis=reference_axis, linear_solver=linear_solver,
                               profile_timings=profile_timings)
    return solve_prk2(domain,solve_stage=stage_solver,realization=REALIZATION,
                      initial_magnetization=initial_magnetization,
                      T=T,num_steps=num_steps,alpha=alpha,A_ex=A_ex,
                      magnetic_options=magnetic_options,profile_timings=profile_timings)
