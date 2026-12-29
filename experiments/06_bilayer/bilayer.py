"""Hu k=2 mechanics on a bonded, traction-free bilayer. Serial DOLFINx/Basix."""
from pathlib import Path
import sys

import basix
from dolfinx import mesh, fem
from mpi4py import MPI
import numpy as np
from scipy import sparse
from petsc4py import PETSc

import initial_data as p
from magnetic import Magnetic

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "elements"))
from hu_k2_cuboid import create_hu_k2_function_space, LOCAL_STRESS_DIMENSION

# Local stress DOFs are xx, yy, zz, xy, xz, yz. Voigt shear entries are tensor components.
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
WEIGHTS = np.array([1., 1., 1., 2., 2., 2.])
CELL = basix.CellType.hexahedron
BITS = basix.geometry(CELL)


def assemble(block, rows, cols, shape):
    # Reuse the same reference block on every cell of a given layer.
    i, j = np.nonzero(block)
    values = np.tile(block[i, j], len(rows))
    return sparse.coo_matrix((values, (rows[:, i].ravel(), cols[:, j].ravel())),
                             shape=shape).tocsr()


def tabulate(elements, x, order=0):
    return [e.basix_element.tabulate(order, x) for e in elements]


def local_blocks(elements, h, material):
    E, nu, density = material
    pts, wt = basix.make_quadrature(CELL, 6)
    wt *= np.prod(h)
    *S, V = tabulate(elements, pts, 1)
    v = V[0]
    # Compliance and divergence on the physical cuboid, with identity mappings.
    a, b = [], []
    for i, (r, s) in enumerate(PAIRS):
        N = S[i][0, :, :, 0]
        row = []
        for j in range(6):
            c = (1+nu)*WEIGHTS[i]*(i == j) - nu*(i < 3 and j < 3)
            row.append((N.T * (wt*c*p.STRESS/E)) @ S[j][0, :, :, 0])
        a.append(row)
        div = (v[:, :, r].T * wt) @ S[i][1+s, :, :, 0] / h[s]
        if r != s:
            div += (v[:, :, s].T * wt) @ S[i][1+r, :, :, 0] / h[r]
        b.append(div)
    mass = np.einsum('q,qik,qjk->ij', wt, v, v, optimize=True)
    mass *= density*(p.HS/p.TIME)**2/p.STRESS
    return np.block(a), np.hstack(b), mass, pts, wt, S, v


class Factor:
    """Reusable sequential MUMPS factor, including the static rigid-motion constraints."""
    def __init__(self, K):
        k = K.tocsr()
        k.eliminate_zeros()
        k.sort_indices()
        self.mat = PETSc.Mat().createAIJ(size=k.shape, csr=(k.indptr, k.indices, k.data),
                                         comm=PETSc.COMM_SELF)
        self.mat.assemble()
        self.ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        self.ksp.setOperators(self.mat)
        self.ksp.setType("preonly")
        self.ksp.getPC().setType("lu")
        self.ksp.getPC().setFactorSolverType("mumps")
        # Extra workspace for delayed pivots in the free-body saddle system.
        self.ksp.getPC().setFactorSetUpSolverType()
        self.ksp.getPC().getFactorMatrix().setMumpsIcntl(14, 150)
        self.ksp.setErrorIfNotConverged(True)
        self.ksp.setUp()
        self.x, self.b = self.mat.createVecs()

    def solve(self, rhs):
        self.b.array[:] = rhs
        self.ksp.solve(self.b, self.x)
        return self.x.array.copy()

    def close(self):
        self.x.destroy()
        self.b.destroy()
        self.ksp.destroy()
        self.mat.destroy()


class Bilayer:
    def __init__(self, n=8, ns=3, nf=1, ratio=.1):
        if MPI.COMM_WORLD.size != 1 or n < 4 or n % 4 or min(ns, nf) < 1 or ratio <= 0:
            raise ValueError("Use one rank, n divisible by four, positive layers and thickness")
        self.n, self.ns, self.nf, self.ratio = n, ns, nf, ratio
        L = p.SPAN
        dom = mesh.create_box(MPI.COMM_SELF, [np.array([0., 0., 0.]), np.array([L, L, float(ns+nf)])],
                              [n, n, ns+nf], cell_type=mesh.CellType.hexahedron)
        xyz = dom.geometry.x
        k = np.rint(xyz[:, 2]).astype(int)
        xyz[:, 2] = np.where(k <= ns, (k-ns)/ns, (k-ns)*ratio/nf)
        xyz[:, :2] -= L/2
        space = create_hu_k2_function_space(dom)
        elements = space.ufl_element().sub_elements
        geom = dom.geometry.dofmap
        base = xyz[geom[:, 0]]
        widths = xyz[geom[:, -1]]-base
        if not np.allclose(xyz[geom], base[:, None, :] + widths[:, None, :]*BITS):
            raise ValueError("Unexpected geometry ordering")
        center = base + widths/2
        film = center[:, 2] > 0
        vertices, mag_cells = np.unique(geom[film], return_inverse=True)
        self.coords = xyz[vertices].copy()
        self.cells = mag_cells.reshape(-1, 8)
        self.mag = Magnetic(self.coords, self.cells, p.ALPHA, p.EXCHANGE)
        if len(vertices) != (n+1)**2*(nf+1) or not np.isclose(self.mag.mass.sum(), L**2*ratio):
            raise ValueError("Bad restriction to film")
        dom.topology.create_connectivity(2, 3)
        facets = mesh.exterior_facet_indices(dom.topology)
        fixed = fem.locate_dofs_topological(space, 2, facets)
        dofs = np.array([space.dofmap.cell_dofs(i) for i in range(len(geom))])
        sig, ss = np.unique(dofs[:, :LOCAL_STRESS_DIMENSION], return_inverse=True)
        ss = ss.reshape(len(geom), -1)
        uu = np.arange(len(geom)*33).reshape(-1, 33)
        self.free = np.flatnonzero(~np.isin(sig, fixed))
        self.size = len(sig)
        self.fdofs = ss[film]
        self.nd = len(self.free)
        self.nu = uu.size
        A = B = M = 0
        rigid = np.empty((len(geom), 33, 6))
        for mask, material in [(~film, p.BASE), (film, p.FILM)]:
            h = widths[mask][0]
            a, b, mass, pts, wt, S, v = local_blocks(elements, h, material)
            A += assemble(a, ss[mask], ss[mask], (self.size, self.size))
            B += assemble(b, uu[mask], ss[mask], (self.nu, self.size))
            M += assemble(mass, uu[mask], uu[mask], (self.nu, self.nu))
            # Six integral constraints against translations and rotations, static solve only.
            coords = base[mask, None, :] + pts*h
            rigid[mask, :, :3] = np.einsum('q,qia->ia', wt, v)
            rotations = np.cross(np.eye(3)[None, None, :, :], coords[:, :, None, :])
            rigid[mask, :, 3:] = np.einsum('q,qia,cqra->cir', wt, v, rotations, optimize=True)
        self.A, self.B, self.M = A[self.free][:, self.free], B[:, self.free], M
        self.R = sparse.csc_matrix(rigid.reshape(-1, 6))
        self._static = self._dynamic = None
        self.residual = 0.
        self._setup_film(S, pts, wt, center[film])
        self._setup_fit(elements[-1], base, widths, center, uu)

    def _setup_film(self, S, pts, wt, center):
        # Project Q1 products once. Reuse the transpose for the effective field.
        self.interior = np.max(abs(center[:, :2]), axis=1) < p.SPAN/4
        phi = np.prod(np.where(BITS[None, :, :], pts[:, None, :], 1-pts[:, None, :]), axis=2)
        self.maps = []
        self.mean_stress = []
        start = 0
        for i, basis in enumerate(S):
            tab = basis[0, :, :, 0]
            stop = start + tab.shape[1]
            coef = (tab.T*wt) @ (phi[:, :, None]*phi[:, None, :]).reshape(len(wt), 64)
            self.maps.append((slice(start, stop), coef*WEIGHTS[i]))
            self.mean_stress.append((slice(start, stop), (wt @ tab)/wt.sum()))
            start = stop

    def _setup_fit(self, element, base, widths, center, uu):
        # Interior Gauss points on the bottom surface avoid ambiguous DG traces at edges.
        mask = (np.max(abs(center[:, :2]), axis=1) < p.SPAN/4) & np.isclose(base[:, 2], -1)
        xy, wt = basix.make_quadrature(basix.CellType.quadrilateral, 5)
        pts = np.column_stack((xy, np.zeros(len(xy))))
        self.uz = element.basix_element.tabulate(0, pts)[0, :, :, 2]
        self.bottom = uu[mask]
        x, y = (base[mask, None, :2]+xy*widths[mask, None, :2]).reshape(-1, 2).T
        self.design = np.column_stack([np.ones_like(x), x, y, x*x/2, y*y/2, x*y])
        self.wt = np.sqrt(np.tile(wt, len(self.bottom)))
        self.fit = np.linalg.pinv(self.design*self.wt[:, None])*self.wt

    def observation(self, sigma, u):
        stress = np.array([np.mean(sigma[self.interior, sl] @ w)
                           for sl, w in self.mean_stress[:2]]) * p.STRESS
        w = (u[self.bottom] @ self.uz.T).ravel()
        coeff = self.fit @ w
        rms = np.linalg.norm(self.wt*(w - self.design @ coeff))/np.linalg.norm(self.wt)
        return stress, coeff[3:5]/p.HS, rms*p.HS

    def strain_load(self, m):
        local = m[self.cells]
        dot = local @ local.transpose(0, 2, 1)
        blocks = []
        for (i, j), (_, P) in zip(PAIRS, self.maps):
            outer = local[:, :, i, None]*local[:, None, :, j]
            if i == j:
                outer -= dot/3
            blocks.append(outer.reshape(-1, 64) @ P.T)
        load = p.KAPPA*np.hstack(blocks)
        return np.bincount(self.fdofs.ravel(), load.ravel(), minlength=self.size)[self.free]

    def coupling(self, m, sigma):
        local = m[self.cells]
        field = np.zeros_like(local)
        for (i, j), (sl, P) in zip(PAIRS, self.maps):
            matrix = (sigma[:, sl] @ P).reshape(-1, 8, 8)
            if i == j:
                field -= (matrix @ local)*(2/3)
            field[:, :, i] += (matrix @ local[:, :, j, None])[:, :, 0]
            field[:, :, j] += (matrix @ local[:, :, i, None])[:, :, 0]
        out = np.zeros_like(m)
        np.add.at(out, self.cells, field)
        return out * (p.KAPPA*p.STRESS/p.S0)

    def film_stress(self, stress):
        full = np.zeros(self.size)
        full[self.free] = stress
        return full[self.fdofs]

    def static(self, m):
        if self._static is None:
            K = sparse.bmat([[self.A, self.B.T, None], [self.B, None, self.R],
                             [None, self.R.T, None]], format='csc')
            self._static = Factor(K)
        e = self.strain_load(m)
        sol = self._static.solve(np.r_[-e, np.zeros(self.nu+6)])
        s, u = sol[:self.nd], sol[self.nd:-6]
        err = np.linalg.norm(np.r_[self.A@s+self.B.T@u+e, self.B@s]) / max(np.linalg.norm(e), 1.e-20)
        self.residual = max(self.residual, err)
        return s, u

    def cn(self, s, u, v, delta, dt):
        if self._dynamic is None or dt != self.dt:
            self.dt = dt
            K = sparse.bmat([[self.A, (.5*dt)*self.B.T],
                             [(.5*dt)*self.B, -self.M]], format='csc')
            if self._dynamic is not None:
                self._dynamic.close()
            self._dynamic = Factor(K)
        inc = self._dynamic.solve(np.r_[-delta-dt*(self.B.T@v), -dt*(self.B@s)])
        ds, dv = inc[:self.nd], inc[self.nd:]
        return s+ds, u + dt*(v+.5*dv), v+dv

    def close(self):
        for solver in (self._static, self._dynamic):
            if solver is not None:
                solver.close()
        self._static = self._dynamic = None
