"""3N field-eliminated solver for the exchange-only LL equation.

Solve (5.2) for the stage magnetization m and recover H from (4.1b).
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
    cross_blocks, destroy, check_stage_equations, field_from_vector, finalize_stage_timings,
    assemble_nodal_block_diagonal, owned_nodal_values, recover_stage_effective_field,
    remove_exact_zeros, solve_mumps,
)

REALIZATION = '3N'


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
        P = np.eye(3)[None, :, :] - xi_nodes[:, :, None]*xi_nodes[:, None, :]
        B = assemble_nodal_block_diagonal(V, alpha*P-C)  # B H = -xi x H - alpha xi x (xi x H)
        BK = B.matMult(K)
        raw_A = BK.copy()
        raw_A.scale(dt*A_ex)
        raw_A.axpy(1.0, M, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        A = remove_exact_zeros(raw_A)
        Bg = M.createVecLeft()
        B.mult(g, Bg)
        b = Mm0.copy()
        b.axpy(dt/vartheta, Bg)
        objects.extend((B, BK, raw_A, A, Bg, b))
        stats['build_seconds'] = MPI.Wtime()-started
        m_vector, direct = solve_mumps(A, b, magnetic_options, 'four_3N_')
        objects.append(m_vector)
        stats.update(direct)
        recovery_started = MPI.Wtime()
        H_vector = recover_stage_effective_field(M, K, mass, m_vector, g, vartheta, A_ex)
        k_vector = m_vector.copy()
        k_vector.axpy(-1, m0.x.petsc_vec)
        k_vector.scale(vartheta/dt)
        objects.extend((H_vector, k_vector))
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
