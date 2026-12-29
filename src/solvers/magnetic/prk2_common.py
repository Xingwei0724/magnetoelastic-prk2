"""Shared pure-exchange Q1/GLL PRK2 time loop for the four algebraic realizations."""

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
import ufl

from solver_utils import (
    setup_q1_gll_discretization, destroy, exchange_energy, max_nodal_unit_defect, global_max,
    normalize_nodal_magnetization,
)

def solve(domain, *, solve_stage, realization, initial_magnetization, T, num_steps, alpha, A_ex,
          magnetic_options, profile_timings=False):
    """Common startup/PRK2 loop; only stage solver and realization vary."""
    T = float(T)
    if T <= 0 or num_steps < 2 or int(num_steps) != num_steps:
        raise ValueError('Require T>0 and integer num_steps>=2')
    alpha = float(alpha)
    A_ex = float(A_ex)
    if alpha < 0 or A_ex <= 0:
        raise ValueError('Require alpha>=0 and A_ex>0')
    magnetic_options = magnetic_options.copy()
    comm = domain.comm
    comm.Barrier()
    started = MPI.Wtime()
    V, M, K, mass, dx_mass = setup_q1_gll_discretization(domain)
    setup_seconds = global_max(comm, MPI.Wtime()-started)
    dt = T/num_steps
    accepted_solutions, stage_solutions, stage_statistics = [], [], []
    diagnostics = []
    second_direction_seconds = accepted_update_seconds = step_diagnostics_seconds = 0.0
    try:
        m_n = fem.Function(V, name='accepted_m')
        m_n.interpolate(initial_magnetization)
        normalize_nodal_magnetization(m_n)
        m_first_projected, m_raw, m_accepted = (fem.Function(V) for _ in range(3))
        max_unit_defect = max_nodal_unit_defect(m_n)
        diagnostics.append(dict(step=0, energy=exchange_energy(K, m_n, A_ex)))
        for step in range(num_steps):
            m_first, H_first, k_first, record = solve_stage(
                V, M, K, mass, m_n, m_n, None, 1, dt, alpha, A_ex, magnetic_options)
            name = 'startup' if step == 0 else 'stage1'
            stage_statistics.append(dict(step=step+1, stage=name, vartheta=1, **record))
            stage_solutions.append(dict(step=step+1, stage=name, m=m_first, H=H_first, k=k_first))
            if step == 0:
                if profile_timings:
                    update_started = MPI.Wtime()
                m_raw.interpolate(m_first)
                m_raw.x.scatter_forward()
            else:
                if profile_timings:
                    direction_started = MPI.Wtime()
                # Only the tangent direction is projected. The load uses the raw first stage.
                m_first_projected.interpolate(m_first)
                normalize_nodal_magnetization(m_first_projected)
                if profile_timings:
                    second_direction_seconds += MPI.Wtime() - direction_started
                m_second, H_second, k_second, record = solve_stage(
                    V, M, K, mass, m_n, m_first_projected, m_first, 2, dt, alpha, A_ex, magnetic_options)
                stage_statistics.append(dict(step=step+1, stage='stage2', vartheta=2, **record))
                stage_solutions.append(dict(step=step+1, stage='stage2', m=m_second, H=H_second, k=k_second))
                # m_raw = m_second + (m_first - m_n)/2
                if profile_timings:
                    update_started = MPI.Wtime()
                m_raw.interpolate(fem.Expression(
                    m_second + 0.5*(m_first-m_n), V.element.interpolation_points))
                m_raw.x.scatter_forward()
            m_accepted.x.array[:] = m_raw.x.array
            m_accepted.x.scatter_forward()
            normalize_nodal_magnetization(m_accepted)
            m_n.x.array[:] = m_accepted.x.array
            m_n.x.scatter_forward()
            if profile_timings:
                diagnostics_started = MPI.Wtime()
                accepted_update_seconds += diagnostics_started - update_started
            accepted_solutions.append(dict(m=m_n.copy()))
            max_unit_defect = max(max_unit_defect, max_nodal_unit_defect(m_n))
            diagnostics.append(dict(step=step+1, energy=exchange_energy(K, m_n, A_ex)))
            if profile_timings:
                step_diagnostics_seconds += MPI.Wtime() - diagnostics_started
        solve_seconds = global_max(comm, MPI.Wtime()-started)
        nodes = V.dofmap.index_map.size_global
        result = {
            'realization':realization, 'V':V, 'dx':dx_mass, 'm':m_n.copy(),
            'H':H_second,
            'accepted_solutions':accepted_solutions, 'stage_solutions':stage_solutions,
            'stage_statistics':stage_statistics, 'diagnostics':diagnostics,
            'T':float(T), 'dt':float(dt), 'num_steps':int(num_steps), 'alpha':alpha, 'A_ex':A_ex,
            'mpi_size':comm.size, 'cells':domain.topology.index_map(domain.topology.dim).size_global,
            'magnetic_nodes':nodes, 'magnetic_dofs':3*nodes,
            'system_dofs':stage_statistics[0]['system_dofs'],
            'stored_nnz_first_normal_stage':stage_statistics[1]['stored_nnz'],
            'exchange_matrix_nnz':int(K.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)['nz_used']),
            'setup_seconds':setup_seconds, 'solve_seconds':solve_seconds,
            'magnetic_stage_seconds':sum(row['stage_total_seconds'] for row in stage_statistics),
            'energy_history':[row['energy'] for row in diagnostics],
            'max_unit_defect':max_unit_defect,
            'max_original_residual':max(row['original_relative_residual'] for row in stage_statistics),
            'max_original_backward_error':max(row['original_backward_error'] for row in stage_statistics),
            'max_relative_tangent_defect':max(row['relative_tangent_defect'] for row in stage_statistics),
            'magnetic_options':magnetic_options,
            'residual_corrections':stage_statistics[0]['residual_corrections'],
            'stores_reference_snapshots':True,
            'records_diagnostics':True,
            'timing_scope':'Solve includes Q1/GLL setup, all magnetic stages, projections and diagnostics; excludes mesh creation, imports and output. Stage times exclude common setup.',
        }
        if profile_timings:
            result['second_direction_seconds'] = global_max(comm, second_direction_seconds)
            result['accepted_update_seconds'] = global_max(comm, accepted_update_seconds)
            result['step_diagnostics_seconds'] = global_max(comm, step_diagnostics_seconds)
    finally:
        destroy((M, K, mass))
    return result
