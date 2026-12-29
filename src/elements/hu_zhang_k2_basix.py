"""Hu--Zhang (2016) k=2 on affine simplices, using Basix and DOLFINx.

There are two distinct objects in this implementation:

* ``reference_stress_element`` is the actual 84-dimensional tensor P4
  reference space (21-dimensional tensor P3 in 2D), defined by Basix.
* ``create_hu_zhang_k2_function_space`` uses a custom modal coefficient
  element and a physical reconstruction. Its explicitly shared DOFs are
  exactly those of Sigma_2,h^+; the reconstructed stress, rather than the
  coefficient vector, is the symmetric H(div) field in every weak form.

This distinction is necessary: the physical vertex/edge tensor frames and
the physical L2-orthogonality in (4.3) are not an ordinary fixed Piola map.
No PDE, material constants, matrix, or solver is defined in this module.
"""
from __future__ import annotations

from functools import lru_cache
import itertools
from types import SimpleNamespace

import basix
import basix.ufl
from dolfinx import cpp, fem
from mpi4py import MPI
import numpy as np
import ufl

from hu_zhang_k2_polynomials import (
    HuZhangK2Basis, HuZhangK2TriangleBasis, indices, lagrange, symmetric_tensors,
)

LOCAL_STRESS_DIMENSION = 84
LOCAL_DISPLACEMENT_DIMENSION = 12
LOCAL_MIXED_DIMENSION = 96


def _cell(dimension):
    return {2: basix.CellType.triangle, 3: basix.CellType.tetrahedron}[dimension]


def _builder(dimension):
    return HuZhangK2Basis() if dimension == 3 else HuZhangK2TriangleBasis()


def _empty_data(cell, value_size):
    topology = basix.topology(cell)
    dimension = len(topology)-1
    x = [[np.zeros((0, dimension)) for _ in entities] for entities in topology]
    M = [[np.zeros((0, value_size, 0, 1)) for _ in entities] for entities in topology]
    return x, M


@lru_cache(None)
def reference_stress_element(dimension=3):
    """Actual tensor polynomial reference HZ2 space, with an L2-dual basis.

    All duals are stored on the cell: geometry-dependent inter-cell sharing
    is performed by the physical coefficient layout, not a fictitious
    geometry-independent Basix entity transformation.
    """
    cell = _cell(dimension)
    vertices = basix.geometry(cell)
    degree = dimension+1
    builder = _builder(dimension)
    coefficients = builder.cell_basis(vertices, np.arange(dimension+1))
    tensors = symmetric_tensors(dimension)
    points, weights = basix.make_quadrature(cell, 2*degree)
    bary = np.column_stack((1-points.sum(axis=1), points))
    phi, _ = lagrange(degree, bary)
    values = np.einsum('qn,nam,aij->qmij', phi,
                      coefficients.reshape(len(indices(degree, dimension)), len(tensors), -1),
                      tensors).reshape(len(points), builder.local_dimension, dimension**2)
    polynomials = basix.tabulate_polynomials(basix.PolynomialType.legendre, cell, degree, points)
    wcoeffs = np.einsum('qmc,pq,q->mcp', values, polynomials, weights).reshape(builder.local_dimension, -1)
    gram = np.einsum('qic,qjc,q->ij', values, values, weights)
    dual = np.linalg.solve(gram, (values.transpose(1,2,0)*weights).reshape(builder.local_dimension, -1))
    x, M = _empty_data(cell, dimension**2)
    x[dimension][0] = points
    M[dimension][0] = dual.reshape(builder.local_dimension, dimension**2, len(points), 1)
    return basix.ufl.custom_element(cell, (dimension, dimension), wcoeffs, x, M, 0,
        basix.MapType.identity, basix.SobolevSpace.L2, True, 2, degree)


@lru_cache(None)
def _coefficient_element(dimension):
    """Cellwise constant carrier of the physical HZ2 modal coefficients."""
    cell = _cell(dimension)
    count = 84 if dimension == 3 else 21
    x, M = _empty_data(cell, 1)
    x[dimension][0] = np.full((1, dimension), 1/(dimension+1))
    M[dimension][0] = np.ones((1,1,1,1))
    scalar = basix.ufl.custom_element(cell, (), np.ones((1,1)), x, M, 0,
        basix.MapType.identity, basix.SobolevSpace.L2, True, 0, 0)
    # Expose the repeated scalar block to FFCx. An opaque count-valued
    # custom element obscures this structure and expands thousands of
    # identical argument tables during mixed-form compilation.
    return basix.ufl.blocked_element(scalar,shape=(count,))


def _mixed_element_and_layout(dimension):
    cell = _cell(dimension)
    topology = basix.topology(cell)
    symmetric_dimension = dimension*(dimension+1)//2
    stress_count = 84 if dimension == 3 else 21
    entity_dofs = [[[] for _ in entities] for entities in topology]
    for node, alpha in enumerate(indices(2, dimension)):
        vertices = set(np.flatnonzero(alpha))
        entity_dimension = len(vertices)-1
        entity = next(i for i,v in enumerate(topology[entity_dimension]) if set(v) == vertices)
        for component in range(symmetric_dimension):
            target = entity_dofs[entity_dimension][entity] if (
                entity_dimension == 0 or component < symmetric_dimension-1
            ) else entity_dofs[dimension][0]
            target.append(symmetric_dimension*node+component)
    base_dimension = symmetric_dimension*len(indices(2, dimension))
    modes = 6 if dimension == 3 else 1
    for opposite in range(dimension+1):
        vertices = set(range(dimension+1))-{opposite}
        facet = next(i for i,v in enumerate(topology[dimension-1]) if set(v) == vertices)
        entity_dofs[dimension-1][facet].extend(range(base_dimension+modes*opposite,
                                                   base_dimension+modes*(opposite+1)))
    displacement_count = dimension*(dimension+1)
    entity_dofs[dimension][0].extend(range(stress_count, stress_count+displacement_count))
    closure = [[[] for _ in entities] for entities in topology]
    for dim, entities in enumerate(topology):
        for entity, vertices in enumerate(entities):
            for lower_dim in range(dim+1):
                for lower_entity, lower_vertices in enumerate(topology[lower_dim]):
                    if set(lower_vertices).issubset(vertices):
                        closure[dim][entity].extend(entity_dofs[lower_dim][lower_entity])
            closure[dim][entity].sort()
    displacement = basix.ufl.element('DG', cell, 1, shape=(dimension,))
    element = basix.ufl.mixed_element([_coefficient_element(dimension), displacement])
    layout = cpp.fem.ElementDofLayout(1, entity_dofs, closure, [], [])
    expected = (6, 5, 6, 18) if dimension == 3 else (3, 3, 9)
    assert tuple(layout.num_entity_dofs(i) for i in range(dimension+1)) == expected
    assert layout.num_dofs == stress_count+displacement_count
    return element, layout


def expected_global_dimension(domain):
    """Actual stress, displacement, and mixed dimensions of this mesh."""
    d = domain.topology.dim
    for i in range(1, d):
        domain.topology.create_entities(i)
    counts = [domain.topology.index_map(i).size_global for i in range(d+1)]
    stress = (6*counts[0]+5*counts[1]+6*counts[2]+6*counts[3] if d == 3
              else 3*counts[0]+3*counts[1]+3*counts[2])
    displacement = d*(d+1)*counts[d]
    return stress, displacement, stress+displacement


def _physical_reconstruction(domain):
    d = domain.topology.dim
    ns = d*(d+1)//2
    count = 84 if d == 3 else 21
    degree = d+1
    # Precompute the complete polynomial basis, once per mesh. Keeping the
    # physical map as a single coefficient matrix avoids expanding the
    # geometry/frame algebra separately in every compiled weak form.
    basis_space = fem.functionspace(domain, basix.ufl.element('DG', _cell(d), degree,
                                     shape=(ns,count), lagrange_variant=basix.LagrangeVariant.equispaced))
    basis = fem.Function(basis_space,name='HZ2_physical_basis')
    points = basis_space.element.interpolation_points
    bary = np.column_stack((1-points.sum(axis=1),points))
    phi, _ = lagrange(degree,bary)
    basis_array = basis.x.array.reshape(-1,ns*count)
    builder = _builder(d)
    cells = domain.topology.index_map(d)
    for cell in range(cells.size_local+cells.num_ghosts):
        vertices = domain.geometry.x[domain.geometry.dofmap[cell], :d]
        ordering = sorted(range(d+1), key=lambda i: tuple(vertices[i]))
        vertex_ids = np.argsort(ordering)
        coefficients = builder.cell_basis(vertices, vertex_ids).reshape(-1,ns,builder.local_dimension)
        basis_array[basis_space.dofmap.cell_dofs(cell)] = np.einsum(
            'pn,nam->pam',phi,coefficients).reshape(len(points),-1)
    basis.x.scatter_forward()
    return SimpleNamespace(dimension=d, ns=ns, basis=basis, diagnostics=builder.diagnostics())


def create_hu_zhang_k2_function_space(domain):
    """Create the HZ2 modal/DG1 space and its exact physical tensor map.

    Use ``stress_tensor(ufl.TrialFunctions(E), E)`` in forms. The first
    mixed component is a modal coefficient vector, not a tensor field.
    Use UFL splitting; low-level subspace/collapse layouts are not defined.
    """
    d = domain.topology.dim
    if d not in (2,3) or domain.geometry.dim != d or domain.basix_cell() != _cell(d):
        raise ValueError('HZ2 requires a full-dimensional triangle or tetrahedron mesh')
    if domain.geometry.dofmap.shape[1] != d+1:
        raise ValueError('Only affine simplex geometry is supported')
    if domain.geometry.x.dtype != np.float64:
        raise TypeError('This implementation requires float64 geometry')
    for i in range(1,d):
        domain.topology.create_entities(i)
    element, layout = _mixed_element_and_layout(d)
    cpp_element = fem.finiteelement(domain.topology.cell_type, element, domain.geometry.x.dtype)
    index_map, index_map_bs, raw_maps = cpp.fem.build_dofmap(domain.comm, domain.topology._cpp_object, layout)
    if len(raw_maps) != 1:
        raise ValueError('Mixed-topology meshes are unsupported')
    cells = domain.topology.index_map(d)
    adjacency = cpp.graph.AdjacencyList_int32(np.asarray(raw_maps[0],dtype=np.int32).reshape(
        cells.size_local+cells.num_ghosts, layout.num_dofs))
    cpp_dofmap = cpp.fem.DofMap(layout,index_map,index_map_bs,adjacency,1)
    cpp_space = cpp.fem.FunctionSpace_float64(domain._cpp_object,cpp_element._cpp_object,cpp_dofmap)
    space = fem.FunctionSpace(domain,element,cpp_space)
    space._hz2 = _physical_reconstruction(domain)
    assert index_map.size_global*index_map_bs == expected_global_dimension(domain)[2]
    return space


def stress_tensor(components, space):
    """Physical symmetric HZ2 stress, for a trial, test, or solution split."""
    q = components[0]
    mapping = space._hz2
    d,ns = mapping.dimension,mapping.ns
    values = ufl.dot(mapping.basis,q)
    tensors = symmetric_tensors(d)
    return ufl.as_matrix([[sum(float(tensors[a,i,j])*values[a] for a in range(ns)
                                 if tensors[a,i,j] != 0) for j in range(d)] for i in range(d)])


create_hu_zhang_tetra_space = create_hu_zhang_k2_function_space

__all__ = ['LOCAL_STRESS_DIMENSION','LOCAL_DISPLACEMENT_DIMENSION','LOCAL_MIXED_DIMENSION',
           'reference_stress_element','create_hu_zhang_k2_function_space',
           'create_hu_zhang_tetra_space','stress_tensor','expected_global_dimension']
