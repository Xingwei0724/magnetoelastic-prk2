"""Axis-aligned 3D Hu ``k=2`` element with an explicit DOLFINx dofmap.

This module implements the full cuboid element from Section 5 of

    J. Hu, SIAM J. Numer. Anal. 53 (2015), 1438--1463.

The local stress and displacement dimensions are 93 and 33.  The individual
scalar stress spaces are anisotropic.  In particular, the trace of
``S_2(x, z) x P_1(y)`` on a horizontal face is ``Q_{2,1}``, which is not
closed under the coordinate exchange used by Basix's generic quadrilateral
face transformations.  Consequently, constructing all six scalar components
as ordinary conforming Basix elements is not valid.

The deliberately narrow workaround used here is:

* construct every Basix subelement as a cell-only discontinuous element, so
  Basix does not invent invalid entity transformations;
* attach the same local duals to Hu's edges, faces, and cell through a custom
  :class:`dolfinx.cpp.fem.ElementDofLayout`;
* let DOLFINx build the global dofmap from this complete layout.

This is supported only on affine, axis-aligned hexahedra whose reference axes
map, with positive scale factors, to the physical ``x``, ``y``, and ``z``
axes in that order.  Rotated, reflected, axis-permuted, skew, curved, or
trilinearly distorted cells are rejected before a function space is created.
The returned space can be used with ``ufl.TrialFunctions``,
``ufl.TestFunctions``, ``ufl.split`` and DOLFINx ``LinearProblem``.  Since the
low-level layout does not define nested sublayouts, callers should not rely on
``V.sub(i)``; use UFL splitting instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import itertools

import basix
import basix.ufl
from dolfinx import cpp, fem
from mpi4py import MPI
import numpy as np


CELL = basix.CellType.hexahedron
GEOMETRIC_DIMENSION = 3

LOCAL_DIAGONAL_DIMENSION = 15
LOCAL_SHEAR_DIMENSION = 16
LOCAL_STRESS_DIMENSION = 93
LOCAL_DISPLACEMENT_DIMENSION = 33
LOCAL_MIXED_DIMENSION = 126

_TOPOLOGY = basix.topology(CELL)
_GEOMETRY = basix.geometry(CELL)


def _empty_layout():
    """Return empty local-dof lists for every hexahedral entity."""

    return [[[] for _ in entities] for entities in _TOPOLOGY]


def _empty_cell_only_data(value_size: int):
    points = [
        [
            np.zeros((0, GEOMETRIC_DIMENSION), dtype=np.float64)
            for _ in entities
        ]
        for entities in _TOPOLOGY
    ]
    matrices = [
        [
            np.zeros((0, value_size, 0, 1), dtype=np.float64)
            for _ in entities
        ]
        for entities in _TOPOLOGY
    ]
    return points, matrices


def _monomial(points: np.ndarray, powers: Sequence[int]) -> np.ndarray:
    values = np.ones(points.shape[0], dtype=np.float64)
    for axis, power in enumerate(powers):
        if power:
            values *= points[:, axis] ** power
    return values


def _centered_linear(points: np.ndarray, axis: int) -> np.ndarray:
    return 2.0 * points[:, axis] - 1.0


def _scalar_wcoeffs(
    monomials: Iterable[Sequence[int]], degree: int
) -> np.ndarray:
    monomials = tuple(tuple(powers) for powers in monomials)
    points, weights = basix.make_quadrature(CELL, 2 * degree + 2)
    polyset = basix.tabulate_polynomials(
        basix.PolynomialType.legendre, CELL, degree, points
    )
    coefficients = np.zeros(
        (len(monomials), polyset.shape[0]), dtype=np.float64
    )
    for row, powers in enumerate(monomials):
        coefficients[row] = polyset @ (
            weights * _monomial(points, powers)
        )
    return coefficients


def _vector_wcoeffs(
    component_monomials: Iterable[tuple[int, Sequence[int]]], degree: int
) -> np.ndarray:
    component_monomials = tuple(
        (component, tuple(powers))
        for component, powers in component_monomials
    )
    points, weights = basix.make_quadrature(CELL, 2 * degree + 2)
    polyset = basix.tabulate_polynomials(
        basix.PolynomialType.legendre, CELL, degree, points
    )
    scalar_dimension = polyset.shape[0]
    coefficients = np.zeros(
        (len(component_monomials), 3 * scalar_dimension),
        dtype=np.float64,
    )
    for row, (component, powers) in enumerate(component_monomials):
        start = component * scalar_dimension
        coefficients[row, start : start + scalar_dimension] = polyset @ (
            weights * _monomial(points, powers)
        )
    return coefficients


def _entity_axes(dimension: int, entity_index: int):
    vertices = _TOPOLOGY[dimension][entity_index]
    coordinates = _GEOMETRY[vertices]
    spans = np.ptp(coordinates, axis=0)
    varying = tuple(int(axis) for axis in np.flatnonzero(spans > 0.5))
    fixed = tuple(int(axis) for axis in np.flatnonzero(spans <= 0.5))
    fixed_values = {axis: float(coordinates[0, axis]) for axis in fixed}
    return varying, fixed, fixed_values


def _face_quadrature(face_index: int, degree: int):
    varying, fixed, fixed_values = _entity_axes(2, face_index)
    if len(varying) != 2 or len(fixed) != 1:
        raise RuntimeError("invalid hexahedral face topology")
    reference_points, weights = basix.make_quadrature(
        basix.CellType.quadrilateral, degree
    )
    points = np.zeros(
        (len(reference_points), GEOMETRIC_DIMENSION), dtype=np.float64
    )
    points[:, varying[0]] = reference_points[:, 0]
    points[:, varying[1]] = reference_points[:, 1]
    points[:, fixed[0]] = fixed_values[fixed[0]]
    return points, weights, varying, fixed[0]


def _diagonal_monomials(axis: int):
    transverse = tuple(other for other in range(3) if other != axis)
    monomials: list[tuple[int, int, int]] = []
    for normal_power in range(3):
        for first_power in range(2):
            for second_power in range(2):
                powers = [0, 0, 0]
                powers[axis] = normal_power
                powers[transverse[0]] = first_power
                powers[transverse[1]] = second_power
                monomials.append(tuple(powers))
    for transverse_axis in (None, *transverse):
        powers = [0, 0, 0]
        powers[axis] = 3
        if transverse_axis is not None:
            powers[transverse_axis] = 1
        monomials.append(tuple(powers))
    if len(monomials) != 15 or len(set(monomials)) != 15:
        raise RuntimeError("malformed diagonal Hu basis")
    return tuple(monomials)


def _shear_monomials(first_axis: int, second_axis: int):
    if first_axis >= second_axis or {first_axis, second_axis} - {0, 1, 2}:
        raise ValueError(
            "shear axes must satisfy 0 <= first_axis < second_axis <= 2"
        )
    remaining_axis = ({0, 1, 2} - {first_axis, second_axis}).pop()
    serendipity_powers = (
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
        (2, 1),
        (1, 2),
    )
    monomials: list[tuple[int, int, int]] = []
    for remaining_power in range(2):
        for first_power, second_power in serendipity_powers:
            powers = [0, 0, 0]
            powers[first_axis] = first_power
            powers[second_axis] = second_power
            powers[remaining_axis] = remaining_power
            monomials.append(tuple(powers))
    if len(monomials) != 16 or len(set(monomials)) != 16:
        raise RuntimeError("malformed shear Hu basis")
    return tuple(monomials)


def _displacement_component_monomials(component: int):
    monomials = list(itertools.product(range(2), repeat=3))
    transverse = tuple(axis for axis in range(3) if axis != component)
    for transverse_axis in (None, *transverse):
        powers = [0, 0, 0]
        powers[component] = 2
        if transverse_axis is not None:
            powers[transverse_axis] = 1
        monomials.append(tuple(powers))
    if len(monomials) != 11 or len(set(monomials)) != 11:
        raise RuntimeError("malformed displacement Hu basis")
    return tuple(monomials)


def _cell_only_scalar_element(
    wcoeffs: np.ndarray,
    interpolation_points: np.ndarray,
    interpolation_matrix: np.ndarray,
    embedded_superdegree: int,
):
    points, matrices = _empty_cell_only_data(value_size=1)
    points[3][0] = np.asarray(interpolation_points, dtype=np.float64)
    matrices[3][0] = np.asarray(interpolation_matrix, dtype=np.float64)
    return basix.ufl.custom_element(
        CELL,
        (),
        wcoeffs,
        points,
        matrices,
        0,
        basix.MapType.identity,
        basix.SobolevSpace.L2,
        True,
        1,
        embedded_superdegree,
    )


def _diagonal_sub_element(axis: int):
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    transverse = tuple(other for other in range(3) if other != axis)
    entity_dofs = _empty_layout()
    point_blocks: list[np.ndarray] = []
    matrix_blocks: list[np.ndarray] = []
    next_dof = 0

    for face_index in range(6):
        face_points, weights, varying, fixed_axis = _face_quadrature(
            face_index, degree=6
        )
        if fixed_axis != axis:
            continue
        if set(varying) != set(transverse):
            raise RuntimeError("unexpected diagonal-face axes")
        first = _centered_linear(face_points, transverse[0])
        second = _centered_linear(face_points, transverse[1])
        modes = np.stack(
            (np.ones_like(weights), first, second, first * second)
        )
        point_blocks.append(face_points)
        matrix_blocks.append(modes * weights[None, :])
        entity_dofs[2][face_index] = list(range(next_dof, next_dof + 4))
        next_dof += 4

    cell_points, cell_weights = basix.make_quadrature(CELL, 8)
    normal = _centered_linear(cell_points, axis)
    first = _centered_linear(cell_points, transverse[0])
    second = _centered_linear(cell_points, transverse[1])
    # Lemma 5.1: three J_1-type moments followed by four Psi_1 moments.
    cell_modes = np.stack(
        (
            normal,
            normal * first,
            normal * second,
            np.ones_like(cell_weights),
            first,
            second,
            first * second,
        )
    )
    point_blocks.append(cell_points)
    matrix_blocks.append(cell_modes * cell_weights[None, :])
    entity_dofs[3][0] = list(range(next_dof, next_dof + 7))
    next_dof += 7

    if next_dof != LOCAL_DIAGONAL_DIMENSION:
        raise RuntimeError(f"diagonal element has {next_dof} duals")
    interpolation_points = np.vstack(point_blocks)
    interpolation_matrix = np.zeros(
        (LOCAL_DIAGONAL_DIMENSION, 1, len(interpolation_points), 1),
        dtype=np.float64,
    )
    dof_offset = 0
    point_offset = 0
    for block in matrix_blocks:
        dof_count, point_count = block.shape
        interpolation_matrix[
            dof_offset : dof_offset + dof_count,
            0,
            point_offset : point_offset + point_count,
            0,
        ] = block
        dof_offset += dof_count
        point_offset += point_count
    element = _cell_only_scalar_element(
        _scalar_wcoeffs(_diagonal_monomials(axis), degree=3),
        interpolation_points,
        interpolation_matrix,
        embedded_superdegree=3,
    )
    if element.dim != LOCAL_DIAGONAL_DIMENSION:
        raise RuntimeError(f"diagonal element dimension is {element.dim}")
    return element, entity_dofs


def _shear_sub_element(first_axis: int, second_axis: int):
    monomials = _shear_monomials(first_axis, second_axis)
    remaining_axis = ({0, 1, 2} - {first_axis, second_axis}).pop()
    entity_dofs = _empty_layout()
    interpolation_points: list[np.ndarray] = []
    # Interior points corresponding to shifted coordinates -1/2 and 1/2.
    levels = np.array((0.25, 0.75), dtype=np.float64)

    for edge_index in range(12):
        varying, fixed, fixed_values = _entity_axes(1, edge_index)
        if varying != (remaining_axis,):
            continue
        points = np.zeros((2, GEOMETRIC_DIMENSION), dtype=np.float64)
        points[:, remaining_axis] = levels
        for axis, value in fixed_values.items():
            points[:, axis] = value
        start = len(interpolation_points)
        interpolation_points.extend(points)
        entity_dofs[1][edge_index] = [start, start + 1]

    for face_index in range(6):
        varying, fixed, fixed_values = _entity_axes(2, face_index)
        fixed_axis = fixed[0]
        if fixed_axis not in (first_axis, second_axis):
            continue
        tangential_axis = (
            second_axis if fixed_axis == first_axis else first_axis
        )
        if set(varying) != {tangential_axis, remaining_axis}:
            raise RuntimeError("unexpected shear-face axes")
        points = np.zeros((2, GEOMETRIC_DIMENSION), dtype=np.float64)
        points[:, fixed_axis] = fixed_values[fixed_axis]
        points[:, tangential_axis] = 0.5
        points[:, remaining_axis] = levels
        start = len(interpolation_points)
        interpolation_points.extend(points)
        entity_dofs[2][face_index] = [start, start + 1]

    if len(interpolation_points) != LOCAL_SHEAR_DIMENSION:
        raise RuntimeError(
            f"shear element has {len(interpolation_points)} point duals"
        )
    interpolation_points_array = np.asarray(
        interpolation_points, dtype=np.float64
    )
    interpolation_matrix = np.eye(
        LOCAL_SHEAR_DIMENSION, dtype=np.float64
    )[:, None, :, None]
    element = _cell_only_scalar_element(
        _scalar_wcoeffs(monomials, degree=2),
        interpolation_points_array,
        interpolation_matrix,
        embedded_superdegree=2,
    )
    if element.dim != LOCAL_SHEAR_DIMENSION:
        raise RuntimeError(f"shear element dimension is {element.dim}")
    return element, entity_dofs


def _displacement_sub_element():
    component_monomials = tuple(
        (component, powers)
        for component in range(3)
        for powers in _displacement_component_monomials(component)
    )
    wcoeffs = _vector_wcoeffs(component_monomials, degree=2)
    cell_points, cell_weights = basix.make_quadrature(CELL, 6)
    centered = 2.0 * cell_points - 1.0
    interpolation_matrix = np.zeros(
        (LOCAL_DISPLACEMENT_DIMENSION, 3, len(cell_points), 1),
        dtype=np.float64,
    )
    row = 0
    for component in range(3):
        transverse = tuple(axis for axis in range(3) if axis != component)
        for powers in itertools.product(range(2), repeat=3):
            mode = np.prod(
                centered ** np.asarray(powers)[None, :], axis=1
            )
            interpolation_matrix[row, component, :, 0] = (
                cell_weights * mode
            )
            row += 1
        shifted_legendre2 = (
            6.0 * cell_points[:, component] ** 2
            - 6.0 * cell_points[:, component]
            + 1.0
        )
        for transverse_axis in (None, *transverse):
            mode = shifted_legendre2
            if transverse_axis is not None:
                mode = mode * centered[:, transverse_axis]
            interpolation_matrix[row, component, :, 0] = (
                cell_weights * mode
            )
            row += 1
    if row != LOCAL_DISPLACEMENT_DIMENSION:
        raise RuntimeError(f"displacement element has {row} duals")

    points, matrices = _empty_cell_only_data(value_size=3)
    points[3][0] = cell_points
    matrices[3][0] = interpolation_matrix
    element = basix.ufl.custom_element(
        CELL,
        (3,),
        wcoeffs,
        points,
        matrices,
        0,
        basix.MapType.identity,
        basix.SobolevSpace.L2,
        True,
        1,
        2,
    )
    if element.dim != LOCAL_DISPLACEMENT_DIMENSION:
        raise RuntimeError(f"displacement element dimension is {element.dim}")
    entity_dofs = _empty_layout()
    entity_dofs[3][0] = list(range(LOCAL_DISPLACEMENT_DIMENSION))
    return element, entity_dofs


def _entity_closure_dofs(entity_dofs):
    closure = _empty_layout()
    for vertex in range(8):
        closure[0][vertex] = list(entity_dofs[0][vertex])
    for edge_index, vertices in enumerate(_TOPOLOGY[1]):
        closure[1][edge_index] = list(entity_dofs[1][edge_index])
        for vertex in vertices:
            closure[1][edge_index].extend(entity_dofs[0][vertex])
    for face_index, vertices in enumerate(_TOPOLOGY[2]):
        vertex_set = set(vertices)
        closure[2][face_index] = list(entity_dofs[2][face_index])
        for edge_index, edge_vertices in enumerate(_TOPOLOGY[1]):
            if set(edge_vertices).issubset(vertex_set):
                closure[2][face_index].extend(entity_dofs[1][edge_index])
        for vertex in vertices:
            closure[2][face_index].extend(entity_dofs[0][vertex])
    closure[3][0] = list(range(LOCAL_MIXED_DIMENSION))
    return closure


def _mixed_element_and_layout():
    subelements_and_dofs = [
        _diagonal_sub_element(0),
        _diagonal_sub_element(1),
        _diagonal_sub_element(2),
        _shear_sub_element(0, 1),
        _shear_sub_element(0, 2),
        _shear_sub_element(1, 2),
        _displacement_sub_element(),
    ]
    dimensions = (
        LOCAL_DIAGONAL_DIMENSION,
        LOCAL_DIAGONAL_DIMENSION,
        LOCAL_DIAGONAL_DIMENSION,
        LOCAL_SHEAR_DIMENSION,
        LOCAL_SHEAR_DIMENSION,
        LOCAL_SHEAR_DIMENSION,
        LOCAL_DISPLACEMENT_DIMENSION,
    )
    entity_dofs = _empty_layout()
    offset = 0
    for (_, subelement_dofs), dimension in zip(
        subelements_and_dofs, dimensions, strict=True
    ):
        for entity_dimension, entities in enumerate(subelement_dofs):
            for entity_index, local_dofs in enumerate(entities):
                entity_dofs[entity_dimension][entity_index].extend(
                    offset + local_dof for local_dof in local_dofs
                )
        offset += dimension
    if offset != LOCAL_MIXED_DIMENSION:
        raise RuntimeError(f"mixed local dimension is {offset}")

    ufl_element = basix.ufl.mixed_element(
        [element for element, _ in subelements_and_dofs]
    )
    closure_dofs = _entity_closure_dofs(entity_dofs)
    layout = cpp.fem.ElementDofLayout(
        1, entity_dofs, closure_dofs, [], []
    )
    counts = tuple(layout.num_entity_dofs(dimension) for dimension in range(4))
    if counts != (0, 2, 8, 54):
        raise RuntimeError(f"unexpected entity-dof counts {counts}")
    if layout.num_dofs != LOCAL_MIXED_DIMENSION:
        raise RuntimeError(f"layout has {layout.num_dofs} local dofs")
    return ufl_element, layout


def assert_axis_aligned_reference_axes(
    domain, *, relative_tolerance: float = 5.0e-13
):
    """Reject meshes outside the componentwise identity-map assumptions."""

    if domain.basix_cell() != CELL:
        raise ValueError("Hu k=2 hand layout requires hexahedral cells")
    if domain.topology.dim != 3 or domain.geometry.dim != 3:
        raise ValueError("Hu k=2 hand layout requires a three-dimensional mesh")
    if domain.geometry.x.dtype != np.float64:
        raise TypeError("Hu k=2 hand layout currently requires float64 geometry")

    cell_map = np.asarray(domain.geometry.dofmap)
    if cell_map.ndim != 2 or cell_map.shape[1] != 8:
        raise ValueError(
            "Hu k=2 hand layout requires affine Q1 hexahedral geometry"
        )
    cell_index_map = domain.topology.index_map(3)
    cell_count = cell_index_map.size_local + cell_index_map.num_ghosts
    coordinates = domain.geometry.x[cell_map[:cell_count]]

    if cell_count:
        origin = coordinates[:, 0]
        axis_vectors = np.stack(
            (
                coordinates[:, 1] - origin,
                coordinates[:, 2] - origin,
                coordinates[:, 4] - origin,
            ),
            axis=1,
        )
        diagonal_lengths = np.stack(
            (
                axis_vectors[:, 0, 0],
                axis_vectors[:, 1, 1],
                axis_vectors[:, 2, 2],
            ),
            axis=1,
        )
        diagonal_part = np.zeros_like(axis_vectors)
        diagonal_part[:, 0, 0] = diagonal_lengths[:, 0]
        diagonal_part[:, 1, 1] = diagonal_lengths[:, 1]
        diagonal_part[:, 2, 2] = diagonal_lengths[:, 2]
        scale = float(np.max(np.abs(diagonal_lengths)))
        axis_defect = float(np.max(np.abs(axis_vectors - diagonal_part)))

        expected = np.empty_like(coordinates)
        expected[:, 0] = origin
        expected[:, 1] = origin + axis_vectors[:, 0]
        expected[:, 2] = origin + axis_vectors[:, 1]
        expected[:, 3] = (
            origin + axis_vectors[:, 0] + axis_vectors[:, 1]
        )
        expected[:, 4] = origin + axis_vectors[:, 2]
        expected[:, 5] = (
            origin + axis_vectors[:, 0] + axis_vectors[:, 2]
        )
        expected[:, 6] = (
            origin + axis_vectors[:, 1] + axis_vectors[:, 2]
        )
        expected[:, 7] = (
            origin
            + axis_vectors[:, 0]
            + axis_vectors[:, 1]
            + axis_vectors[:, 2]
        )
        affine_defect = float(np.max(np.abs(coordinates - expected)))
        minimum_length = float(np.min(diagonal_lengths))
    else:
        scale = 0.0
        axis_defect = 0.0
        affine_defect = 0.0
        minimum_length = np.inf

    global_scale = domain.comm.allreduce(scale, op=MPI.MAX)
    global_axis_defect = domain.comm.allreduce(axis_defect, op=MPI.MAX)
    global_affine_defect = domain.comm.allreduce(affine_defect, op=MPI.MAX)
    global_minimum_length = domain.comm.allreduce(
        minimum_length, op=MPI.MIN
    )
    tolerance = relative_tolerance * max(1.0, global_scale)
    invalid = (
        global_minimum_length <= tolerance
        or global_axis_defect > tolerance
        or global_affine_defect > tolerance
    )
    if invalid:
        raise ValueError(
            "unsupported hexahedral geometry: reference axes must map with "
            "positive diagonal scaling to physical x/y/z; "
            f"min scale={global_minimum_length:.3e}, "
            f"axis defect={global_axis_defect:.3e}, "
            f"affine defect={global_affine_defect:.3e}"
        )


def create_hu_k2_function_space(domain):
    """Create the 126-DOF local Hu stress/displacement function space.

    The UFL fields, in order, are

    ``sigma11, sigma22, sigma33, sigma12, sigma13, sigma23, displacement``.
    """

    assert_axis_aligned_reference_axes(domain)
    domain.topology.create_entities(1)
    domain.topology.create_entities(2)
    ufl_element, layout = _mixed_element_and_layout()
    cpp_element = fem.finiteelement(
        domain.topology.cell_type, ufl_element, domain.geometry.x.dtype
    )
    if cpp_element.space_dimension != LOCAL_MIXED_DIMENSION:
        raise RuntimeError(
            f"compiled element dimension is {cpp_element.space_dimension}"
        )

    index_map, index_map_bs, raw_dofmaps = cpp.fem.build_dofmap(
        domain.comm, domain.topology._cpp_object, layout
    )
    if len(raw_dofmaps) != 1:
        raise RuntimeError("mixed-topology meshes are not supported")
    cell_index_map = domain.topology.index_map(3)
    cell_count = cell_index_map.size_local + cell_index_map.num_ghosts
    raw = np.asarray(raw_dofmaps[0], dtype=np.int32)
    expected_size = cell_count * LOCAL_MIXED_DIMENSION
    if raw.size != expected_size:
        raise RuntimeError(
            f"raw dofmap has {raw.size} entries, expected {expected_size}"
        )
    adjacency = cpp.graph.AdjacencyList_int32(
        raw.reshape(cell_count, LOCAL_MIXED_DIMENSION)
    )
    cpp_dofmap = cpp.fem.DofMap(
        layout, index_map, index_map_bs, adjacency, 1
    )
    cpp_space = cpp.fem.FunctionSpace_float64(
        domain._cpp_object, cpp_element._cpp_object, cpp_dofmap
    )
    return fem.FunctionSpace(domain, ufl_element, cpp_space)


def create_hu_k2_displacement_space(domain):
    """Create the discontinuous 33-DOF Hu displacement space.

    Unlike the stress component, all displacement degrees of freedom are
    cell-local.  DOLFINx can therefore build this subspace directly from the
    custom Basix element; no hand-written inter-cell dof layout is needed.
    """

    assert_axis_aligned_reference_axes(domain)
    ufl_element, _ = _displacement_sub_element()
    space = fem.functionspace(domain, ufl_element)
    if space.element.space_dimension != LOCAL_DISPLACEMENT_DIMENSION:
        raise RuntimeError(
            "compiled displacement element dimension is "
            f"{space.element.space_dimension}"
        )
    return space


def expected_global_dimension(nx: int, ny: int, nz: int):
    """Return ``(stress, displacement, total)`` on a box grid."""

    if min(nx, ny, nz) < 1:
        raise ValueError("all cell counts must be positive")
    cells = nx * ny * nz
    edges = (
        nx * (ny + 1) * (nz + 1)
        + (nx + 1) * ny * (nz + 1)
        + (nx + 1) * (ny + 1) * nz
    )
    faces = (
        (nx + 1) * ny * nz
        + nx * (ny + 1) * nz
        + nx * ny * (nz + 1)
    )
    stress = 2 * edges + 8 * faces + 21 * cells
    displacement = 33 * cells
    return stress, displacement, stress + displacement


__all__ = [
    "LOCAL_STRESS_DIMENSION",
    "LOCAL_DISPLACEMENT_DIMENSION",
    "LOCAL_MIXED_DIMENSION",
    "assert_axis_aligned_reference_axes",
    "create_hu_k2_displacement_space",
    "create_hu_k2_function_space",
    "expected_global_dimension",
]
