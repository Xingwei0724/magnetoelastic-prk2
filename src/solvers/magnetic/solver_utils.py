"""Q1/GLL, PETSc bookkeeping and diagnostics; no stage equations or time loop."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from itertools import count

import basix.ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

_prefix_ids = count()
RESIDUAL_TOLERANCE = 1.0e-10
RESIDUAL_CORRECTIONS = 2


def normalize_nodal_magnetization(field):
    # Normalize owned nodes before synchronizing ghost values.
    V = field.function_space
    owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    values = field.x.array[:owned].reshape((-1, 3))
    lengths = np.linalg.norm(values, axis=1)
    minimum = V.mesh.comm.allreduce(float(np.min(lengths, initial=np.inf)), MPI.MIN)
    if minimum < 1.0e-13:
        raise FloatingPointError('Nodal normalization encountered a zero vector')
    values[:] /= lengths[:, None]
    field.x.scatter_forward()


def destroy(objects):
    seen = set()
    for obj in reversed(objects):
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            obj.destroy()


def remove_exact_zeros(A):
    """Discard only values == 0; never truncate a nonzero coefficient."""
    ia, ja, values = A.getValuesCSR()
    keep = values != 0
    prefix = np.concatenate(([0], np.cumsum(keep, dtype=PETSc.IntType)))
    new_ia = np.asarray(prefix[ia], dtype=PETSc.IntType)
    result = PETSc.Mat().createAIJ(size=A.getSizes(),
        csr=(new_ia, ja[keep].copy(), values[keep].copy()), comm=A.comm)
    result.assemble()
    return result


def setup_q1_gll_discretization(domain):
    """Assemble the diagonal mass M and exchange stiffness K in (5.9) using Q1/GLL."""
    if domain.basix_cell() != basix.CellType.hexahedron:
        raise ValueError('This experiment uses Cartesian hexahedral Q1/GLL meshes')
    element = basix.ufl.element('Q', domain.basix_cell(), 1, shape=(3,))
    V = fem.functionspace(domain, element)
    if V.dofmap.index_map_bs != 3:
        raise RuntimeError('Expected three magnetic components per node')
    dx_mass = ufl.Measure('dx', domain=domain,
                         metadata={'quadrature_rule': 'GLL', 'quadrature_degree': 1})
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    raw_M = fem_petsc.assemble_matrix(fem.form(ufl.inner(trial, test) * dx_mass))
    raw_M.assemble()
    mass = raw_M.getDiagonal()
    begin, end = mass.getOwnershipRange()
    count_local, count_global = mass.getLocalSize(), mass.getSize()
    M = PETSc.Mat().createAIJ(size=((count_local, count_global), (count_local, count_global)),
                            nnz=(1, 0), comm=domain.comm)
    M.setDiagonal(mass)
    M.assemble()
    raw_M.destroy()
    raw_K = fem_petsc.assemble_matrix(fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx_mass))
    raw_K.assemble()
    K = remove_exact_zeros(raw_K)
    raw_K.destroy()
    if domain.comm.allreduce(float(np.min(mass.array_r, initial=np.inf)), MPI.MIN) <= 0:
        raise RuntimeError('The GLL mass must be positive')
    node_begin, node_end = V.dofmap.index_map.local_range
    if (begin, end) != (3*node_begin, 3*node_end):
        raise RuntimeError('PETSc and the blocked Q1 node ordering disagree')
    return V, M, K, mass, dx_mass


def owned_nodal_values(field):
    V = field.function_space
    owned = 3 * V.dofmap.index_map.size_local
    return field.x.array[:owned].reshape((-1, 3))


def cross_blocks(xi_nodes):
    """Build the blocks C_i v = xi_i cross v defined before (5.11) in Section 5.2."""
    C = np.zeros((len(xi_nodes), 3, 3), dtype=PETSc.ScalarType)
    x, y, z = xi_nodes.T
    C[:, 0, 1], C[:, 0, 2] = -z, y
    C[:, 1, 0], C[:, 1, 2] = z, -x
    C[:, 2, 0], C[:, 2, 1] = -y, x
    return C


def assemble_nodal_block_diagonal(V, blocks):
    """Distributed 3-by-q blocks, with q=3, 1 or 2 coefficients per node."""
    local_nodes = V.dofmap.index_map.size_local
    global_nodes = V.dofmap.index_map.size_global
    begin, end = V.dofmap.index_map.local_range
    q = blocks.shape[2]
    if blocks.shape != (local_nodes, 3, q):
        raise ValueError('Invalid nodal block shape')
    columns = q*np.arange(begin, end)[:, None] + np.arange(q)[None, :]
    columns = np.repeat(columns[:, None, :], 3, axis=1).reshape(-1)
    values = np.asarray(blocks, dtype=PETSc.ScalarType).reshape(-1)
    keep = values != 0
    prefix = np.concatenate(([0], np.cumsum(keep, dtype=PETSc.IntType)))
    ia = np.asarray(prefix[np.arange(3*local_nodes+1)*q], dtype=PETSc.IntType)
    A = PETSc.Mat().createAIJ(size=((3*local_nodes, 3*global_nodes),
                                  (q*local_nodes, q*global_nodes)),
        csr=(ia, np.asarray(columns[keep], dtype=PETSc.IntType), values[keep].copy()), comm=V.mesh.comm)
    A.assemble()
    return A


def block_matrix(blocks):
    """Assemble the displayed block matrix; retain its actual MPI field maps."""
    A = PETSc.Mat().createNest(blocks, comm=blocks[0][0].comm)
    A.assemble()
    row_sets, column_sets = A.getNestISs()
    row_maps = [index.getIndices().copy() for index in row_sets]
    column_maps = [index.getIndices().copy() for index in column_sets]
    # convert(None) is in-place in the installed petsc4py.
    A.convert('aij')
    compact = remove_exact_zeros(A)
    A.destroy()
    return compact, row_maps, column_maps


def block_rhs(A, row_maps, fields):
    b = A.createVecLeft()
    b.set(0)
    for indices, field in zip(row_maps, fields):
        b.setValues(indices, field.array_r, addv=PETSc.InsertMode.INSERT)
    b.assemble()
    return b


def split_block_vector(x, column_maps, templates):
    """Use PETSc field index sets, not a serial-only concatenation assumption."""
    fields = []
    for indices, template in zip(column_maps, templates):
        field = template.duplicate()
        begin, end = field.getOwnershipRange()
        source = PETSc.IS().createGeneral(indices, comm=x.comm)
        target = PETSc.IS().createStride(end-begin, first=begin, step=1, comm=x.comm)
        scatter = PETSc.Scatter().create(x, source, field, target)
        scatter.scatter(x, field, addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        scatter.destroy()
        source.destroy()
        target.destroy()
        fields.append(field)
    return fields


def field_from_vector(V, vector, name):
    field = fem.Function(V, name=name)
    field.x.array[:vector.getLocalSize()] = vector.array_r
    field.x.scatter_forward()
    return field


def apply_residual_corrections(A, b, x, ksp):
    """Two residual corrections reuse the stage LU factors."""
    residual, correction = b.duplicate(), x.duplicate()
    try:
        for _ in range(RESIDUAL_CORRECTIONS):
            A.mult(x, residual)
            residual.aypx(-1.0, b)
            ksp.solve(residual, correction)
            x.axpy(1.0, correction)
    finally:
        residual.destroy()
        correction.destroy()


def solve_mumps(A, b, options, prefix):
    """One identical direct-solver policy for every realization and stage."""
    options = options.copy()
    required = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps'}
    if any(options.get(key) != value for key, value in required.items()):
        raise ValueError('All four realizations require preonly/LU/MUMPS')
    ksp = PETSc.KSP().create(A.comm)
    x = A.createVecRight()
    try:
        ksp.setOptionsPrefix(prefix + f'{next(_prefix_ids)}_')
        ksp.setOperators(A)
        database = PETSc.Options()
        database.prefixPush(ksp.getOptionsPrefix())
        try:
            for key, value in options.items():
                database[key] = value
            ksp.setFromOptions()
        finally:
            for key in options:
                del database[key]
            database.prefixPop()
        started = MPI.Wtime()
        ksp.setUp()
        factor_seconds = MPI.Wtime() - started
        started = MPI.Wtime()
        ksp.solve(b, x)
        solve_seconds = MPI.Wtime() - started
        started = MPI.Wtime()
        apply_residual_corrections(A, b, x, ksp)
        correction_seconds = MPI.Wtime() - started
        reason = int(ksp.getConvergedReason())
        if reason <= 0:
            raise RuntimeError(f'MUMPS solve failed, KSP reason {reason}')
        return x, {'factor_seconds': factor_seconds, 'backsolve_seconds': solve_seconds,
                   'correction_seconds': correction_seconds, 'residual_corrections': RESIDUAL_CORRECTIONS,
                   'ksp_reason': reason, 'ksp_type': ksp.getType(), 'pc_type': ksp.getPC().getType(),
                   'factor_solver': ksp.getPC().getFactorSolverType(), 'system_dofs': int(A.getSize()[0]),
                   'stored_nnz': int(A.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)['nz_used'])}
    except Exception:
        x.destroy()
        raise
    finally:
        ksp.destroy()


def recover_stage_effective_field(M, K, mass, m_vector, g, vartheta, A_ex):
    """Recover H from (4.1b) using M, K and g from (5.9) and (5.10).

    The nodal vectors satisfy M H = g - vartheta * A_ex * K m.
    """
    H = M.createVecRight()
    K.mult(m_vector, H)
    H.scale(-vartheta*A_ex)
    H.axpy(1, g)
    H.pointwiseDivide(H, mass)
    return H


def check_stage_equations(M, K, mass, m0, xi, m, H, k, g, dt, vartheta, alpha, A_ex):
    """Check the original 6N equations and normwise backward error."""
    objects = []
    try:
        r1, r2, Mm0, Km, MH = [M.createVecRight() for _ in range(5)]
        objects.extend((r1, r2, Mm0, Km, MH))
        Mm0.pointwiseMult(mass, m0.x.petsc_vec)
        r1.pointwiseMult(mass, m.x.petsc_vec)
        r1.axpy(-1, Mm0)
        direction, values = owned_nodal_values(xi), owned_nodal_values(H)
        P_H = values - direction*np.sum(direction*values, axis=1)[:, None]
        B_H = alpha*P_H - np.cross(direction, values)
        r1.array_w[:] -= (dt/vartheta)*mass.array_r*B_H.reshape(-1)
        K.mult(m.x.petsc_vec, Km)
        MH.pointwiseMult(mass, H.x.petsc_vec)
        r2.array_w[:] = MH.array_r + vartheta*A_ex*Km.array_r - g.array_r
        norm1 = r1.norm()/max(Mm0.norm(), 1e-30)
        norm2 = r2.norm()/max(g.norm()+MH.norm()+abs(vartheta*A_ex)*Km.norm(), Mm0.norm(), 1e-30)
        combined = np.hypot(r1.norm(), r2.norm())/max(np.hypot(Mm0.norm(), g.norm()), 1e-30)
        comm = m.function_space.mesh.comm
        offsets, _, entries = K.getValuesCSR()
        row_sums = np.zeros(len(offsets)-1)
        nonempty = np.flatnonzero(np.diff(offsets))
        row_sums[nonempty] = np.add.reduceat(np.abs(entries), offsets[nonempty])
        B = alpha*(np.eye(3)[None, :, :] - direction[:, :, None]*direction[:, None, :]) - cross_blocks(direction)
        top_sums = mass.array_r*(1 + abs(dt/vartheta)*np.sum(np.abs(B), axis=2).reshape(-1))
        bottom_sums = mass.array_r + abs(vartheta*A_ex)*row_sums
        matrix_norm = comm.allreduce(max(float(np.max(top_sums, initial=0.)),
                                        float(np.max(bottom_sums, initial=0.))), MPI.MAX)
        infinity = PETSc.NormType.INFINITY
        solution_norm = max(m.x.petsc_vec.norm(infinity), H.x.petsc_vec.norm(infinity))
        rhs_norm = max(Mm0.norm(infinity), g.norm(infinity))
        residual_norm = max(r1.norm(infinity), r2.norm(infinity))
        backward_error = residual_norm/max(matrix_norm*solution_norm + rhs_norm, 1e-30)
        tangent_abs = comm.allreduce(float(np.max(np.abs(np.sum(direction*owned_nodal_values(k), axis=1)), initial=0.)), MPI.MAX)
        k_scale = comm.allreduce(float(np.max(np.linalg.norm(owned_nodal_values(k), axis=1), initial=0.)), MPI.MAX)
        if not np.all(np.isfinite((norm1, norm2, combined, backward_error))) or backward_error > RESIDUAL_TOLERANCE:
            raise RuntimeError(f'Original magnetic equation backward error failed: {backward_error}; RHS-relative residual: {combined}')
        return {'original_row1_residual':float(norm1), 'original_row2_residual':float(norm2),
                'original_relative_residual':float(combined), 'original_backward_error':float(backward_error),
                'tangent_defect':float(tangent_abs),
                'relative_tangent_defect':float(tangent_abs/max(1.,k_scale))}
    finally:
        destroy(objects)


def finalize_stage_timings(comm, stats, started):
    stats['stage_total_seconds'] = MPI.Wtime()-started
    keys = [key for key in stats if key.endswith('_seconds')]
    local = np.asarray([stats[key] for key in keys])
    maximum = np.empty_like(local)
    comm.Allreduce(local, maximum, op=MPI.MAX)
    stats.update(zip(keys, map(float, maximum)))
    return stats


def exchange_energy(K, m, A_ex):
    temporary = K.createVecLeft()
    try:
        K.mult(m.x.petsc_vec, temporary)
        return 0.5*A_ex*float(m.x.petsc_vec.dot(temporary).real)
    finally:
        temporary.destroy()


def max_nodal_unit_defect(field):
    values = np.linalg.norm(owned_nodal_values(field), axis=1)
    return field.function_space.mesh.comm.allreduce(float(np.max(np.abs(values-1), initial=0.)), MPI.MAX)


def global_max(comm, value):
    return float(comm.allreduce(float(value), MPI.MAX))
