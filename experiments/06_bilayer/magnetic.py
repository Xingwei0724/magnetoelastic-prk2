"""Projected PRK2 with Q1/GLL quadrature on a hexahedral film."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


class Magnetic:
    def __init__(self, coords, cells, alpha, exchange=1.):
        coords = np.asarray(coords, dtype=float)
        cells = np.asarray(cells, dtype=np.intp)
        n = len(coords)
        self.alpha = float(alpha)
        self.exchange = float(exchange)
        self.min_predictor = np.inf
        self.max_residual = 0.

        # The three bits of a Basix vertex index give its local coordinates.
        axes = np.array([1, 2, 4])
        edges = coords[cells[:, axes]] - coords[cells[:, :1]]
        lengths = np.linalg.norm(edges, axis=2)
        if np.any(lengths <= 0):
            raise ValueError("Degenerate film cell")
        volume = lengths.prod(axis=1)
        self.mass = np.bincount(cells.ravel(), np.repeat(volume / 8, 8), minlength=n)
        if np.any(self.mass <= 0):
            raise ValueError("All magnetic nodes must belong to the film")

        # Each edge carries a gradient quadrature weight of |K|/4.
        vertices = np.arange(8)
        starts = np.array([vertices[(vertices & bit) == 0] for bit in axes])
        i = cells[:, starts].ravel()
        j = cells[:, starts + axes[:, None]].ravel()
        w = np.repeat(volume[:, None] / (4 * lengths**2), 4)
        self.stiffness = sparse.coo_matrix(
            (np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
            shape=(n, n),
        ).tocsr()
        self._M = sparse.diags(self.mass.repeat(3), format="csr")
        self._K = sparse.kron(self.stiffness, sparse.eye(3), format="csr")

    def _project(self, raw):
        lengths = np.linalg.norm(raw, axis=1)
        if not np.all(np.isfinite(lengths)) or lengths.min() <= 0:
            raise FloatingPointError("Invalid magnetic predictor")
        self.min_predictor = min(self.min_predictor, float(lengths.min()))
        return raw / lengths[:, None]

    def _increment(self, xi, base, load, dt, theta):
        # C H = xi cross H. Eliminate H and apply exchange to base + theta*d.
        x, y, z = xi.T
        zero = np.zeros_like(x)
        cross = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=1).reshape(-1, 3, 3)
        nodes = np.arange(len(xi))
        torque = sparse.bsr_matrix(
            (cross + self.alpha * (cross @ cross), nodes, np.arange(len(xi) + 1)),
            shape=self._M.shape,
        ).tocsr()
        matrix = self._M - dt * self.exchange * (torque @ self._K)
        force = self.exchange * (self.stiffness @ base) - load
        rhs = (dt / theta) * (torque @ force.ravel())
        d = spsolve(matrix, rhs)
        residual = np.linalg.norm(matrix @ d - rhs) / max(np.linalg.norm(rhs), 1.e-300)
        self.max_residual = max(self.max_residual, float(residual))
        return d.reshape(-1, 3)

    def step(self, m, m_prev, dt, load_first, load_second=None):
        """Use assembled nodal loads, extrapolated by the caller. Start with m_prev=None."""
        if dt <= 0 or (m_prev is not None and load_second is None):
            raise ValueError("Expected dt > 0 and both loads for a regular PRK2 step")
        d1 = self._increment(m, m, load_first, dt, 1)
        first = self._project(m + d1)
        if m_prev is None:
            return first
        # Combine the unprojected first increment as 2*m2 - m1_raw = m - d1 + 2*d2.
        d2 = self._increment(first, m - d1, load_second, dt, 2)
        return self._project(m + d2 + .5 * d1)
