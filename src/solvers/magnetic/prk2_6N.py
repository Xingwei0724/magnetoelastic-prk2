"""6N auxiliary-field solver for the exchange-only LL equation.

Solve (4.1) for the stage magnetization m and the effective field H.
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from mpi4py import MPI
import numpy as np

from prk2_common import solve as solve_prk2
from solver_utils import (
    block_matrix, block_rhs, cross_blocks, destroy, check_stage_equations, field_from_vector,
    finalize_stage_timings, assemble_nodal_block_diagonal, owned_nodal_values, solve_mumps,
    split_block_vector,
)

REALIZATION = '6N'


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

        MB = B.copy()
        MB.diagonalScale(L=mass)
        MB.scale(-dt/vartheta)
        vartheta_AK = K.copy()
        vartheta_AK.scale(vartheta*A_ex)
        objects.extend((B, MB, vartheta_AK))

        # [ M, -(dt/vartheta) M B ; vartheta A_ex K, M ] [m;H] = [M m0;g].
        A, row_maps, column_maps = block_matrix([[M, MB], [vartheta_AK, M]])
        b = block_rhs(A, row_maps, (Mm0, g))
        objects.extend((A, b))
        stats['build_seconds'] = MPI.Wtime()-started

        x, direct = solve_mumps(A, b, magnetic_options, 'four_6N_')
        objects.append(x)
        stats.update(direct)

        recovery_started = MPI.Wtime()
        m_vector, H_vector = split_block_vector(x, column_maps, (Mm0, g))
        k_vector = m_vector.copy()
        k_vector.axpy(-1, m0.x.petsc_vec)
        k_vector.scale(vartheta/dt)
        objects.extend((m_vector, H_vector, k_vector))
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
