"""Polynomial construction of the three-dimensional Hu--Zhang k=2 space.

Source: Hu--Zhang, M3AS 26 (2016), (3.4), (3.6), (4.3)--(4.6).
The degree-two base space is enriched by six modes per face.
Each face lift has its prescribed traction, divergence in P1, zero tensor
mean, and L2 orthogonality to the six-dimensional space M2(K).  These
conditions characterize the face bubbles in the cited definition.  P4
nodal coefficients below are an evaluation representation, not DG stresses.

This module has no Firedrake dependency, so the local polynomial identities
can also be checked independently of the finite-element assembly.
"""

from functools import lru_cache
import itertools

import numpy as np


EDGES = tuple(itertools.combinations(range(4), 2))
SYMMETRIC_TENSORS = np.zeros((6, 3, 3))
SYMMETRIC_TENSORS[0, 0, 0] = 1.0
SYMMETRIC_TENSORS[1, 1, 1] = 1.0
SYMMETRIC_TENSORS[2, 2, 2] = 1.0
for _index, (_i, _j) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
    SYMMETRIC_TENSORS[_index, _i, _j] = 1.0 / np.sqrt(2.0)
    SYMMETRIC_TENSORS[_index, _j, _i] = 1.0 / np.sqrt(2.0)


@lru_cache(None)
def indices(degree, dimension=3):
    return np.asarray([
        alpha for alpha in itertools.product(range(degree + 1), repeat=dimension + 1)
        if sum(alpha) == degree
    ], dtype=int)


def lagrange(degree, barycentric):
    """Equispaced tetrahedral Lagrange values and reference gradients."""
    barycentric = np.asarray(barycentric, dtype=float)
    dimension = barycentric.shape[1] - 1
    alpha = indices(degree, dimension)
    values = np.ones((len(barycentric), len(alpha)))
    derivatives = np.zeros((len(barycentric), len(alpha), dimension + 1))
    for node, powers in enumerate(alpha):
        factors, slopes = [], []
        for coordinate, power in enumerate(powers):
            terms = [
                (degree * barycentric[:, coordinate] - j) / (power - j)
                for j in range(power)
            ]
            factor = np.ones(len(barycentric))
            for term in terms:
                factor *= term
            slope = np.zeros(len(barycentric))
            for j in range(power):
                term = np.full(len(barycentric), degree / (power - j))
                for ell in range(power):
                    if ell != j:
                        term *= terms[ell]
                slope += term
            factors.append(factor)
            slopes.append(slope)
        for factor in factors:
            values[:, node] *= factor
        for coordinate in range(dimension + 1):
            derivative = slopes[coordinate].copy()
            for other in range(dimension + 1):
                if other != coordinate:
                    derivative *= factors[other]
            derivatives[:, node, coordinate] = derivative
    return values, derivatives[:, :, 1:] - derivatives[:, :, :1]


@lru_cache(None)
def quadrature(order=8):
    """Tensor Gauss--Duffy rule; order eight integrates degree twelve."""
    points, weights = np.polynomial.legendre.leggauss(order)
    points, weights = (points + 1.0) / 2.0, weights / 2.0
    barycentric, result_weights = [], []
    for i, j, ell in itertools.product(range(order), repeat=3):
        a, b, c = points[[i, j, ell]]
        x, y, z = a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c
        barycentric.append((1.0 - x - y - z, x, y, z))
        result_weights.append(
            weights[i] * weights[j] * weights[ell]
            * (1.0 - a)**2 * (1.0 - b)
        )
    return np.asarray(barycentric), np.asarray(result_weights)


@lru_cache(None)
def reference_mass():
    points, weights = quadrature()
    values, _ = lagrange(4, points)
    return values.T @ (weights[:, None] * values)


def mass_apply(coefficients):
    shape = coefficients.shape
    values = coefficients.reshape(35, 6, -1)
    return np.einsum("ij,jam->iam", reference_mass(), values).reshape(shape)


def symmetric_product(a, b):
    return (np.outer(a, b) + np.outer(b, a)) / np.sqrt(2.0)


def entity_frame(points):
    if len(points) == 2:
        tangent = points[1] - points[0]
        tangent /= np.linalg.norm(tangent)
        # Adjacent cells normalize the same edge with slightly different roundoff.
        # Resolve near ties identically; an arbitrary argmin can rotate the shared
        # five-component frame on non-binary mesh sizes such as N=6.
        magnitudes = np.abs(tangent)
        axis = np.flatnonzero(magnitudes <= magnitudes.min() + 1e-12)[0]
        auxiliary = np.eye(3)[axis]
        normal1 = np.cross(tangent, auxiliary)
        normal1 /= np.linalg.norm(normal1)
        normal2 = np.cross(tangent, normal1)
        return np.asarray([
            symmetric_product(tangent, normal1),
            symmetric_product(tangent, normal2),
            np.outer(normal1, normal1), np.outer(normal2, normal2),
            symmetric_product(normal1, normal2), np.outer(tangent, tangent),
        ])
    return SYMMETRIC_TENSORS


def cell_keys(vertex_ids):
    """Shared normal-traction coefficients and local zero-traction coefficients."""
    cell_key = tuple(sorted(vertex_ids))
    keys = []
    for alpha in indices(2):
        point_key = tuple(sorted(
            (int(vertex_ids[i]), int(alpha[i])) for i in range(4) if alpha[i]
        ))
        dimension = len(point_key) - 1
        shared = 6 if dimension == 0 else 5
        for component in range(6):
            keys.append((0, dimension, point_key, component) if component < shared
                        else (1, cell_key, point_key, component))
    for opposite in range(4):
        face_key = tuple(sorted(vertex_ids[i] for i in range(4) if i != opposite))
        keys.extend((2, face_key, mode) for mode in range(6))
    return keys


class HuZhangK2Basis:
    def __init__(self):
        self.face_modes = 6
        self.local_dimension = 84
        self._geometry_cache = {}
        self._basis_cache = {}
        self.maximum_lift_residual = 0.0
        self.maximum_mean_residual = 0.0
        self.maximum_m2_residual = 0.0

    def _geometry(self, normalized):
        jacobian = (normalized[1:] - normalized[0]).T
        key = tuple(np.round(jacobian.ravel(), 13))
        if key in self._geometry_cache:
            return self._geometry_cache[key]
        p4_nodes = indices(4) / 4.0
        p3_nodes = indices(3) / 3.0
        p2_values, _ = lagrange(2, p4_nodes)
        _, gradient = lagrange(4, p3_nodes)
        gradient = gradient @ np.linalg.inv(jacobian)
        divergence = np.einsum(
            "pnj,aij->pina", gradient, SYMMETRIC_TENSORS
        ).reshape(60, 210)
        bubbles = []
        for i, j in EDGES:
            tangent = normalized[j] - normalized[i]
            tangent /= np.linalg.norm(tangent)
            tensor = np.einsum("aij,i,j->a", SYMMETRIC_TENSORS, tangent, tangent)
            scalar = p4_nodes[:, i] * p4_nodes[:, j]
            bubbles.append(np.einsum("n,nl,a->nal", scalar, p2_values, tensor))
        bubble = np.concatenate(bubbles, axis=2).reshape(210, 60)
        bubble_divergence = divergence @ bubble
        left, singular, right = np.linalg.svd(bubble_divergence, full_matrices=True)
        rank = int(np.count_nonzero(singular > singular[0] * 2e-12))
        if rank != 54:
            raise RuntimeError(f"P4 zero-normal-trace bubble divergence rank is {rank}, not 54")
        inverse = (right[:rank].T / singular[:rank]) @ left[:, :rank].T
        m2 = bubble @ right[rank:].T
        mass_m2 = mass_apply(m2)
        gram = m2.T @ mass_m2
        volume = abs(np.linalg.det(jacobian)) / 6.0
        p1_mass = volume * (np.ones((4, 4)) + np.eye(4)) / 20.0
        geometry = {
            "divergence": divergence, "bubble": bubble, "inverse": inverse,
            "m2": m2, "mass_m2": mass_m2, "gram": gram,
            "p1_mass": p1_mass, "p3_nodes": p3_nodes,
        }
        self._geometry_cache[key] = geometry
        return geometry

    def cell_basis(self, vertices, vertex_ids):
        vertices = np.asarray(vertices, dtype=float)
        scale = max(np.linalg.norm(vertices[j] - vertices[i]) for i, j in EDGES)
        normalized = (vertices - vertices[0]) / scale
        key = (tuple(np.round(normalized[1:].ravel(), 13)),
               tuple(np.argsort(vertex_ids)))
        if key in self._basis_cache:
            return self._basis_cache[key]
        p4_nodes = indices(4) / 4.0
        base_values, _ = lagrange(2, p4_nodes)
        frames = []
        for alpha in indices(2):
            local = sorted((i for i in range(4) if alpha[i]), key=lambda i: vertex_ids[i])
            frames.append(entity_frame(normalized[local]))
        frame_coefficients = np.einsum("ndij,aij->nda", np.asarray(frames), SYMMETRIC_TENSORS)
        base = np.einsum("pn,nda->pand", base_values, frame_coefficients).reshape(210, -1)
        geometry = self._geometry(normalized)
        enrichments = []
        face_mass = (np.ones((3, 3)) + np.eye(3)) / 12.0
        for opposite in range(4):
            local = sorted((i for i in range(4) if i != opposite), key=lambda i: vertex_ids[i])
            face = normalized[local]
            cross = np.cross(face[1] - face[0], face[2] - face[0])
            area = np.linalg.norm(cross) / 2.0
            normal = cross / (2.0 * area)
            outward_sign = -np.sign(np.dot(normal, normalized[opposite] - face[0]))
            center = np.mean(face, axis=0)
            face_scale = max(np.linalg.norm(face[j] - face[i])
                             for i, j in itertools.combinations(range(3), 2))
            rotations = np.stack([
                np.cross(axis, (face - center) / face_scale) for axis in np.eye(3)
            ], axis=2)
            rigid = np.concatenate((np.broadcast_to(np.eye(3), (3, 3, 3)), rotations), axis=2)
            # Weighted face moments: integral(b_F q v) = integral(rigid v), v in P1.
            traction_coefficients = 105.0 * rigid - 15.0 * rigid.sum(axis=0, keepdims=True)
            traction = np.einsum("pi,iam->pam", p4_nodes[:, local], traction_coefficients)
            face_bubble = np.prod(p4_nodes[:, local], axis=1)
            normal_component = np.einsum("pam,a->pm", traction, normal)
            tensor = (
                np.einsum("pim,j->pijm", traction, normal)
                + np.einsum("i,pjm->pijm", normal, traction)
                - np.einsum("pm,i,j->pijm", normal_component, normal, normal)
            ) * face_bubble[:, None, None, None]
            seed = np.einsum("pijm,aij->pam", tensor, SYMMETRIC_TENSORS).reshape(210, self.face_modes)
            moments = np.zeros((4, 3, self.face_modes))
            moments[local] = outward_sign * area * np.einsum("ij,jam->iam", face_mass, rigid)
            linear_coefficients = np.linalg.solve(geometry["p1_mass"], moments.reshape(4, -1))
            target = (geometry["p3_nodes"] @ linear_coefficients).reshape(60, self.face_modes)
            lift = seed + geometry["bubble"] @ (
                geometry["inverse"] @ (target - geometry["divergence"] @ seed)
            )
            lift -= geometry["m2"] @ np.linalg.solve(
                geometry["gram"], geometry["mass_m2"].T @ lift
            )
            residual = np.linalg.norm(geometry["divergence"] @ lift - target) / max(np.linalg.norm(target), 1.0)
            m2_residual = np.linalg.norm(geometry["mass_m2"].T @ lift) / max(np.linalg.norm(lift), 1.0)
            mean = np.einsum("n,nam->am", reference_mass().sum(axis=0), lift.reshape(35, 6, -1))
            mean_residual = np.linalg.norm(mean) / max(np.linalg.norm(lift), 1.0)
            self.maximum_lift_residual = max(self.maximum_lift_residual, float(residual))
            self.maximum_mean_residual = max(self.maximum_mean_residual, float(mean_residual))
            self.maximum_m2_residual = max(self.maximum_m2_residual, float(m2_residual))
            if max(residual, m2_residual, mean_residual) > 2e-10:
                raise RuntimeError("Low-order face lift fails its defining polynomial identities")
            enrichments.append(lift)
        result = np.concatenate((base, *enrichments), axis=1)
        if result.shape != (210, self.local_dimension):
            raise RuntimeError("Incorrect low-order stress dimension")
        self._basis_cache[key] = result
        return result

    def diagnostics(self):
        return {
            "elastic_degree": 2, "face_modes": self.face_modes,
            "local_stress_dimension": self.local_dimension,
            "face_lift_divergence_relative_error": self.maximum_lift_residual,
            "face_lift_zero_mean_error": self.maximum_mean_residual,
            "face_lift_m2_orthogonality_error": self.maximum_m2_residual,
            "cached_geometry_count": len(self._geometry_cache),
            "cached_cell_basis_count": len(self._basis_cache),
        }


def symmetric_tensors(dimension):
    """An orthonormal Cartesian basis; Frobenius shear weights are preserved."""
    result = []
    for i in range(dimension):
        tensor = np.zeros((dimension, dimension))
        tensor[i, i] = 1.0
        result.append(tensor)
    for i, j in itertools.combinations(range(dimension), 2):
        tensor = np.zeros((dimension, dimension))
        tensor[i, j] = tensor[j, i] = 1 / np.sqrt(2)
        result.append(tensor)
    return np.asarray(result)


class HuZhangK2TriangleBasis:
    """P2(S) + one B_F^2 cubic lift per edge: (4.3), (4.4), (4.6).

    M2 is zero-dimensional in 2D. Edge rotation traces are orthogonal to
    constant vectors. Zero tensor mean fixes the P1 divergence target;
    the zero-traction P3 bubble correction then fixes the lift uniquely.
    """

    local_dimension = 21
    face_modes = 1

    def __init__(self):
        self._geometry_cache = {}
        self._basis_cache = {}
        self.maximum_lift_residual = self.maximum_mean_residual = 0.0

    def cell_basis(self, vertices, vertex_ids):
        vertices = np.asarray(vertices, dtype=float)
        edges = tuple(itertools.combinations(range(3), 2))
        scale = max(np.linalg.norm(vertices[j] - vertices[i]) for i, j in edges)
        points = (vertices - vertices[0]) / scale
        key = (tuple(np.round(points[1:].ravel(), 13)), tuple(np.argsort(vertex_ids)))
        if key in self._basis_cache:
            return self._basis_cache[key]
        jacobian = (points[1:] - points[0]).T
        tensors = symmetric_tensors(2)
        nodes = indices(3, 2) / 3
        p2, _ = lagrange(2, nodes)
        frames = []
        for alpha in indices(2, 2):
            local = sorted(np.flatnonzero(alpha), key=lambda i: vertex_ids[i])
            if len(local) == 1:
                frames.append(tensors)
            else:
                tangent = points[local[1]] - points[local[0]]
                tangent /= np.linalg.norm(tangent)
                normal = np.array((-tangent[1], tangent[0]))
                frames.append((np.outer(normal, normal), symmetric_product(tangent, normal),
                               np.outer(tangent, tangent)))
        components = np.einsum('ndij,aij->nda', frames, tensors)
        base = np.einsum('pn,nda->pand', p2, components).reshape(30, 18)
        p2_nodes = indices(2, 2) / 2
        _, gradient = lagrange(3, p2_nodes)
        gradient = gradient @ np.linalg.inv(jacobian)
        divergence = np.einsum('pnj,aij->pina', gradient, tensors).reshape(12, 30)
        p1, _ = lagrange(1, nodes)
        bubbles = []
        for i, j in edges:
            tangent = points[j] - points[i]
            tangent /= np.linalg.norm(tangent)
            tensor = np.einsum('aij,i,j->a', tensors, tangent, tangent)
            bubbles.append(np.einsum('p,pl,a->pal', nodes[:, i]*nodes[:, j], p1, tensor))
        bubble = np.concatenate(bubbles, axis=2).reshape(30, 9)
        db = divergence @ bubble
        inverse = np.linalg.pinv(db, rcond=2e-12)
        if np.linalg.matrix_rank(db, tol=np.linalg.norm(db)*2e-12) != 9:
            raise RuntimeError('Triangle P3 zero-traction divergence must have rank nine')
        area = abs(np.linalg.det(jacobian))/2
        p1_mass = area*(np.ones((3, 3))+np.eye(3))/12
        face_mass = (np.ones((2, 2))+np.eye(2))/6
        lifts = []
        for opposite in range(3):
            local = sorted((i for i in range(3) if i != opposite), key=lambda i: vertex_ids[i])
            edge = points[local]
            length = np.linalg.norm(edge[1]-edge[0])
            tangent = (edge[1]-edge[0])/length
            normal = np.array((-tangent[1], tangent[0]))
            outward = -np.sign(np.dot(normal, points[opposite]-edge[0]))
            rigid = np.array((-.5, .5))[:, None]*normal[None, :]
            # Inverse of the b_edge-weighted P1 mass applied to the P1 mass.
            traction_coefficients = 10*rigid-2*rigid.sum(axis=0, keepdims=True)
            traction = nodes[:, local] @ traction_coefficients
            normal_component = traction @ normal
            seed_tensor = (np.einsum('pi,j->pij', traction, normal)
                           + np.einsum('i,pj->pij', normal, traction)
                           - np.einsum('p,i,j->pij', normal_component, normal, normal))
            seed_tensor *= np.prod(nodes[:, local], axis=1)[:, None, None]
            seed = np.einsum('pij,aij->pa', seed_tensor, tensors).reshape(30, 1)
            moments = np.zeros((3, 2))
            moments[local] = outward*length*(face_mass @ rigid)
            target = (p2_nodes @ np.linalg.solve(p1_mass, moments)).reshape(12, 1)
            lift = seed+bubble @ (inverse @ (target-divergence @ seed))
            residual = np.linalg.norm(divergence @ lift-target)/max(np.linalg.norm(target), 1)
            # A cubic polynomial's integral is obtained with an exact Duffy rule.
            t, w = np.polynomial.legendre.leggauss(5)
            t, w = (t+1)/2, w/2
            bary = np.array([(1-a-(1-a)*b, a, (1-a)*b) for a in t for b in t])
            weights = np.array([wa*wb*(1-a) for a,wa in zip(t,w) for wb in w])
            phi, _ = lagrange(3, bary)
            mean = np.einsum('q,qn,nam->am', weights, phi, lift.reshape(10,3,1))
            mean_error = np.linalg.norm(mean)/max(np.linalg.norm(lift), 1)
            self.maximum_lift_residual = max(self.maximum_lift_residual, float(residual))
            self.maximum_mean_residual = max(self.maximum_mean_residual, float(mean_error))
            if max(residual, mean_error) > 2e-10:
                raise RuntimeError('Triangle B_F^2 lift violates its defining identities')
            lifts.append(lift)
        result = np.concatenate((base, *lifts), axis=1)
        self._basis_cache[key] = result
        return result

    def diagnostics(self):
        return dict(elastic_degree=2, face_modes=1, local_stress_dimension=21,
                    face_lift_divergence_relative_error=self.maximum_lift_residual,
                    face_lift_zero_mean_error=self.maximum_mean_residual,
                    face_lift_m2_orthogonality_error=0.0,
                    cached_cell_basis_count=len(self._basis_cache))
