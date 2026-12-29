"""4N multiplier solver for the exchange-only LL equation.

Solve (5.8) for the stage derivative k and the scalar multiplier lambda_h.
H_parallel stores lambda_h, the nodal normal component of the effective field.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from mpi4py import MPI
import numpy as np
from petsc4py import PETSc

from prk2_common import solve as solve_prk2
from solver_utils import (
    block_matrix, block_rhs, cross_blocks, destroy, check_stage_equations, field_from_vector,
    finalize_stage_timings, global_max, assemble_nodal_block_diagonal, owned_nodal_values,
    recover_stage_effective_field, solve_mumps, split_block_vector,
)

REALIZATION = '4N'


def solve_stage(V, M, K, mass, m0, xi, m_ex, vartheta, dt, alpha, A_ex, magnetic_options):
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
        Q_parallel = assemble_nodal_block_diagonal(V, xi_nodes[:, :, None])
        MQ_parallel = Q_parallel.copy()
        MQ_parallel.diagonalScale(L=mass)
        Q_parallel_T_M = Q_parallel.transposeMatMult(M)
        zero = Q_parallel.createVecRight()
        zero.set(0)
        objects.extend((Q_parallel, MQ_parallel, Q_parallel_T_M, zero))
        A, row_maps, column_maps = block_matrix([[A_xi, MQ_parallel], [Q_parallel_T_M, None]])
        b = block_rhs(A, row_maps, (r, zero))
        objects.extend((A, b))
        stats['build_seconds'] = MPI.Wtime()-started
        x, direct = solve_mumps(A, b, magnetic_options, 'four_4N_')
        objects.append(x)
        stats.update(direct)
        recovery_started = MPI.Wtime()
        k_vector, H_parallel = split_block_vector(x, column_maps, (r, zero))
        m_vector = k_vector.copy()
        m_vector.scale(dt/vartheta)
        m_vector.axpy(1.0, m0.x.petsc_vec)
        H_vector = recover_stage_effective_field(M, K, mass, m_vector, g, vartheta, A_ex)
        objects.extend((k_vector, H_parallel, m_vector, H_vector))
        normal = np.sum(xi_nodes*H_vector.array_r.reshape((-1, 3)), axis=1)
        stats['multiplier_normal_field_error'] = global_max(comm, np.max(np.abs(H_parallel.array_r-normal), initial=0.))
        m = field_from_vector(V, m_vector, 'm_stage')
        H = field_from_vector(V, H_vector, 'H_stage')
        k = field_from_vector(V, k_vector, 'k_stage')
        stats['recovery_seconds'] = MPI.Wtime()-recovery_started
        stats.update(check_stage_equations(M, K, mass, m0, xi, m, H, k, g, dt, vartheta, alpha, A_ex))
    finally:
        destroy(objects)
    return m, H, k, finalize_stage_timings(comm, stats, started)


def solve(domain, *, initial_magnetization, T, num_steps, alpha, A_ex, magnetic_options):
    """Bind this stage realization and forward the explicit solver inputs."""
    return solve_prk2(domain,solve_stage=solve_stage,realization=REALIZATION,
                      initial_magnetization=initial_magnetization,
                      T=T,num_steps=num_steps,alpha=alpha,A_ex=A_ex,
                      magnetic_options=magnetic_options)
