"""Write the accepted FeCoSiB fields on the Cartesian visualization grid."""
import json

import basix
import basix.ufl
import numpy as np
import ufl
from dolfinx import fem

from prk2_optimized import stiffness, stress_tensor


def grid_keys(xyz, cells, lengths, *, centered=False):
    spacing = lengths / cells
    shift = 0.5 if centered else 0.0
    index = np.rint(xyz / spacing - shift).astype(np.int64)
    shape = cells if centered else cells + 1
    if np.any(index < 0) or np.any(index >= shape) or not np.allclose(
            xyz, (index + shift) * spacing, atol=2e-11, rtol=0):
        raise ValueError("Field output requires the affine Cartesian FeCoSiB grid")
    return index[..., 0] + shape[0] * (index[..., 1] + shape[1] * index[..., 2])


def grid_order(parts, size):
    keys = np.concatenate(parts)
    order = np.argsort(keys)
    if not np.array_equal(keys[order], np.arange(size)):
        raise ValueError("MPI field samples must cover the output grid exactly once")
    return order


def save_snapshot(path, **data):
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)


class FieldOutput:
    def __init__(self, path, domain, settings, time_scale):
        self.path, self.domain, self.comm = path, domain, domain.comm
        self.settings, self.time_scale = settings, time_scale
        self.cells, self.lengths = np.array(settings["cells"]), np.array(settings["geometry"])
        self.case_number = 0

        # Use owned cells and number both cells and vertices by Cartesian position.
        self.local_cells = np.arange(domain.topology.index_map(3).size_local, dtype=np.int32)
        vertices = domain.geometry.x[domain.geometry.dofmap[self.local_cells], :3]
        cell_keys = grid_keys(vertices.mean(axis=1), self.cells, self.lengths, centered=True)
        cell_keys = self.comm.gather(cell_keys, root=0)

        # Cellwise Q2 samples retain both Hu displacement traces at shared vertices.
        element = basix.ufl.element("Lagrange", domain.basix_cell(), 2, shape=(3,),
                                   discontinuous=True, lagrange_variant=basix.LagrangeVariant.equispaced)
        sampling_space = fem.functionspace(domain, element)
        self.q2_points = sampling_space.element.interpolation_points
        sample_dofs = np.array([sampling_space.dofmap.cell_dofs(c) for c in self.local_cells],
                               dtype=np.int32).reshape(-1, len(self.q2_points))
        q2_xyz = sampling_space.tabulate_dof_coordinates()[sample_dofs, :3]
        q2_xyz = self.comm.gather(q2_xyz, root=0)
        self._on_root(self._save_mesh, cell_keys, q2_xyz)

    def _on_root(self, operation, *args):
        # Report rank-zero I/O errors before any rank enters the next solve.
        result, error = None, None
        if self.comm.rank == 0:
            try:
                result = operation(*args)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = self.comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(f"Field output in {self.path}: {error}")
        return result

    def _save_mesh(self, cell_keys, q2_xyz):
        self.cell_order = grid_order(cell_keys, int(np.prod(self.cells)))
        q2_xyz = np.concatenate(q2_xyz)[self.cell_order]
        nx, ny, nz = self.cells
        k, j, i = np.indices((nz + 1, ny + 1, nx + 1))
        xyz = np.column_stack((i.ravel(), j.ravel(), k.ravel())) * (self.lengths / self.cells)
        k, j, i = np.indices((nz, ny, nx))
        first = (i + (nx + 1) * (j + (ny + 1) * k)).ravel()
        layer = (nx + 1) * (ny + 1)
        offsets = np.array([0, 1, nx + 2, nx + 1,
                            layer, layer + 1, layer + nx + 2, layer + nx + 1])
        corners = np.flatnonzero(np.all((self.q2_points == 0) | (self.q2_points == 1), axis=1))
        vertex_keys = grid_keys(q2_xyz[:, corners], self.cells, self.lengths)
        length_m = self.settings["ell_ex_m"]

        self.path.mkdir(parents=True)
        save_snapshot(self.path / "mesh.npz", xyz=xyz, connectivity=first[:, None] + offsets,
                      q2_xyz=q2_xyz, q2_reference_points=self.q2_points,
                      q2_corner_indices=corners, displacement_vertex_keys=vertex_keys,
                      ell_ex_m=length_m, stress_scale_Pa=self.settings["stress_scale_Pa"],
                      velocity_scale_m_per_s=length_m * self.time_scale)

    def _start_case(self, path, case, vertex_keys):
        vertex_order = grid_order(vertex_keys, int(np.prod(self.cells + 1)))
        (path / "fields").mkdir(parents=True)
        info = dict(**case, case_number=self.case_number, experiment=self.settings["experiment"],
                    method=self.settings["method"], steps=self.settings["steps"],
                    time_ns=self.settings["time_ns"])
        (path / "case.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"Saving selected fields in {path}", flush=True)
        return vertex_order

    def observe_case(self, solver, means):
        direct = self.settings["experiment"] == "direct"
        if direct and means.case["field_mT"] == 0:
            return means
        steps = self.settings["steps"]
        if direct:
            selected = {0, steps//4, steps//2, steps}
        else:
            selected = {0, steps} if means.case["traction_Pa"] == 0 else {steps}
        self.case_number += 1
        path = self.path / f"case_{self.case_number:02d}"
        magnetic_space = solver.m_n.function_space
        owned_vertices = magnetic_space.dofmap.index_map.size_local
        vertex_keys = grid_keys(magnetic_space.tabulate_dof_coordinates()[:owned_vertices, :3],
                                self.cells, self.lengths)
        vertex_keys = self.comm.gather(vertex_keys, root=0)
        vertex_order = self._on_root(self._start_case, path, means.case, vertex_keys)

        displacement = fem.Expression(solver.u_h, self.q2_points)
        if solver.elasticity_backend == "hu":
            components = ufl.split(solver.elastic_state)
            sigma, velocity = stress_tensor(components), components[6]
        else:
            sigma = stiffness(ufl.sym(ufl.grad(solver.u_h))
                              - solver.model.magnetostrain(solver.m_n), solver.model)
            velocity = solver.elastic_state
        center_fields = ufl.as_vector([sigma[0, 0], sigma[1, 1], sigma[2, 2],
                                       sigma[0, 1], sigma[0, 2], sigma[1, 2],
                                       velocity[0], velocity[1], velocity[2]])
        mechanics = fem.Expression(center_fields, np.full((1, 3), 0.5))

        def observer(step, time, m, state):
            means(step, time, m, state)
            if step not in selected:
                return
            u_q2 = displacement.eval(self.domain, self.local_cells).reshape(-1, len(self.q2_points), 3)
            center = mechanics.eval(self.domain, self.local_cells).reshape(-1, 9)
            nodes = self.comm.gather(m.x.array.reshape(-1, 3)[:owned_vertices], root=0)
            u_q2 = self.comm.gather(u_q2, root=0)
            center = self.comm.gather(center, root=0)
            self._on_root(self._save_step, path, step, time, vertex_order, nodes, u_q2, center)

        return observer

    def _save_step(self, path, step, time, vertex_order, nodes, u_q2, center):
        m = np.concatenate(nodes)[vertex_order]
        u_q2 = np.concatenate(u_q2)[self.cell_order]
        center = np.concatenate(center)[self.cell_order]
        if not all(np.all(np.isfinite(field)) for field in (m, u_q2, center)):
            raise FloatingPointError(f"Non-finite field values at step {step}")
        save_snapshot(path / "fields" / f"step_{step:04d}.npz",
                      step=step, time_ns=time / self.time_scale * 1e9,
                      m=m, u_q2=u_q2, sigma_center=center[:, :6], v_center=center[:, 6:])
