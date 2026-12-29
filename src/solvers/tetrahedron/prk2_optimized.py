"""FEniCSx tetrahedral KMV1--HZ2 accelerated PRK2--CN solver and self-convergence errors."""
import os
from itertools import count
from pathlib import Path
import sys

# Set thread counts before importing DOLFINx and NumPy, also for direct imports.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import basix.ufl
from dolfinx import fem, la
from dolfinx.fem.petsc import LinearProblem, assemble_matrix, assemble_vector, assign
from petsc4py import PETSc
import numpy as np
import ufl
from mpi4py import MPI

import initial_data as data

element_dir = Path(__file__).resolve().parents[2] / "elements"
sys.path.insert(0, str(element_dir))
from hu_zhang_tetra import (LOCAL_STRESS_DIMENSION, create_hu_zhang_tetra_space,
                            stress_tensor)

_prefix_ids = count()

def normalize(field):
    # Compute the minimum nodal length across MPI ranks before projecting.
    V = field.function_space
    owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    values = field.x.array[:owned].reshape((-1, 3))
    lengths = np.linalg.norm(values, axis=1)
    minimum = V.mesh.comm.allreduce(float(np.min(lengths, initial=np.inf)), MPI.MIN)
    if minimum < 1.0e-13:
        raise FloatingPointError("Nodal normalization encountered a zero vector")
    values[:] /= lengths[:, None]
    field.x.scatter_forward()


def derivative_magnetostrain(m, v):
    # Derivative of the trace-free magnetostrain at m in direction v.
    return data.kappa * (ufl.outer(m, v) + ufl.outer(v, m)
                        - 2 * ufl.inner(m, v) * ufl.Identity(3) / 3)


class _FixedMatrixProblem(LinearProblem):
    """Reuse the CN matrix and the previous magnetostrictive load."""

    def __init__(self, *args, initial_load, **kwargs):
        super().__init__(*args, **kwargs)
        if self.bcs:
            raise ValueError("Fixed elastic operator expects weak displacement boundary conditions")
        dofmap = self.u.function_space.dofmap
        self._previous_load, self._next_load = (
            la.vector(dofmap.index_map, bs=dofmap.index_map_bs, dtype=PETSc.ScalarType)
            for _ in range(2)
        )
        self._initial_load = initial_load
        self.matrix_assemblies = 0
        self.solve_calls = 0
        self._matrix_ready = False

    def reset_load(self):
        self._previous_load.petsc_vec.array_w[:] = self._initial_load

    def invalidate_matrix(self):
        self._matrix_ready = False
        # Reset the PETSc preconditioner or numerical factorization when dt changes.
        self.solver.getPC().setReusePreconditioner(False)

    def solve(self, previous_state):
        if not self._matrix_ready:
            self.A.zeroEntries()
            assemble_matrix(self.A, self.a, bcs=self.bcs)
            self.A.assemble()
            self._matrix_ready = True
            self.matrix_assemblies += 1

        self._next_load.array.fill(0.0)
        next_load = self._next_load.petsc_vec
        assemble_vector(next_load, self.L)
        next_load.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        # Apply the transpose of the CN matrix to the old fields and add the change in load.
        self.A.multTranspose(previous_state.x.petsc_vec, self.b)
        self.b.axpy(1.0, next_load)
        self.b.axpy(-1.0, self._previous_load.petsc_vec)
        self.solver.solve(self.b, self.x)
        self.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        assign(self.x, self.u)
        self._previous_load, self._next_load = self._next_load, self._previous_load
        self.solve_calls += 1
        return self.u


class _MagneticStages(LinearProblem):
    """Assemble two changing stage operators into one matrix/KSP workspace."""

    def __init__(self, a_first, L_first, a_second, L_second, *, outputs, **kwargs):
        super().__init__(a_first, L_first, u=outputs[0], **kwargs)
        if self.bcs:
            raise ValueError("Shared magnetic stages expect no strong Dirichlet boundary conditions")
        self.forms = ((self.a, self.L),
                      (fem.form(a_second, dtype=PETSc.ScalarType),
                       fem.form(L_second, dtype=PETSc.ScalarType)))
        self.outputs = outputs
        self.matrix_assemblies = [0, 0]

    def solve(self, stage):
        a, L = self.forms[stage]
        # Both forms have the same W x W block sparsity; values change at every stage.
        self.A.zeroEntries()
        assemble_matrix(self.A, a, bcs=self.bcs)
        self.A.assemble()
        with self.b.localForm() as local:
            local.set(0.0)
        assemble_vector(self.b, L)
        self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        output = self.outputs[stage]
        # Keep each stage's own previous solution as its nonzero initial guess.
        assign(output, self.x)
        self.solver.solve(self.b, self.x)
        self.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        assign(self.x, output)
        self.matrix_assemblies[stage] += 1
        return output


def _symmetric_components(tensor):
    return ufl.as_vector([tensor[0, 0], tensor[1, 1], tensor[2, 2],
                          tensor[0, 1], tensor[0, 2], tensor[1, 2]])


def _symmetric_tensor(values):
    # Reconstructing the tensor gives weight two to off-diagonal squares in its norm.
    return ufl.as_matrix([[values[0], values[3], values[4]],
                          [values[3], values[1], values[5]],
                          [values[4], values[5], values[2]]])


def _interpolate_dg(expression, domain, degree, shape):
    element = basix.ufl.element(
        "Lagrange", domain.basix_cell(), degree, shape=shape,
        discontinuous=True, lagrange_variant=basix.LagrangeVariant.gl_warped)
    field = fem.Function(fem.functionspace(domain, element))
    field.interpolate(fem.Expression(expression, field.function_space.element.interpolation_points))
    field.x.scatter_forward()
    return field


class PRK2Solver:
    """Reusable PRK2--CN solver for fixed mesh, materials, quadrature and options."""

    def __init__(self, domain, quadrature_degree=8, *, magnetic_options, elasticity_options):
        if quadrature_degree < 8:
            raise ValueError("The enriched stress products require degree-eight integration")
        dt = fem.Constant(domain, PETSc.ScalarType(1.0))
        # KMV1 uses continuous P1 with the four-vertex rule below for the mass pairing.
        element = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(3,))
        V = fem.functionspace(domain, element)
        E = create_hu_zhang_tetra_space(domain)
        U = fem.functionspace(domain, basix.ufl.element("DG", domain.basix_cell(), 1, shape=(3,)))
        W = fem.functionspace(domain, basix.ufl.mixed_element([element, element]))
        # Use standard dx for exchange gradients, magnetoelasticity, mechanics and error norms.
        # Use vertex quadrature for mass, cross products and damping.
        dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": quadrature_degree})
        dx_mass = ufl.Measure("dx", domain=domain, metadata={
            "quadrature_rule": "custom",
            "quadrature_points": basix.geometry(basix.CellType.tetrahedron),
            "quadrature_weights": np.full(4, 1.0 / 24.0),
        })
        prefix = f"tet_optimized_{next(_prefix_ids)}_"
        # Initialize the nodal magnetization and solve mechanical equilibrium at t=0.
        m_n = fem.Function(V, name="accepted_m")
        m_n.interpolate(data.m0)
        normalize(m_n)
        m_previous = fem.Function(V)
        m_hat, m_first_projected, m_raw, m_accepted = (fem.Function(V) for _ in range(4))
        elastic_state = fem.Function(E, name="elastic_state")
        previous_state = fem.Function(E)
        trial, test = ufl.TrialFunctions(E), ufl.TestFunctions(E)
        sigma, displacement = stress_tensor(trial, E), trial[1]
        tau, w = stress_tensor(test, E), test[1]
        state_components = ufl.split(elastic_state)
        # Reconstruct physical HZ2 stresses before evaluating the mixed forms.
        a_initial = (ufl.inner(data.compliance(sigma), tau)
                     + ufl.inner(displacement, ufl.div(tau))
                     + ufl.inner(ufl.div(sigma), w)) * dx
        L_initial = -ufl.inner(data.magnetostrain(m_n), tau) * dx
        initial_elasticity = LinearProblem(
            a_initial, L_initial, u=elastic_state, petsc_options=elasticity_options.copy(),
            petsc_options_prefix=prefix + "el_initial_",
        )
        initial_elasticity.solve()
        # Cache owned coefficients of the assembled equilibrium right-hand side.
        initial_load = initial_elasticity.b.array_r.copy()
        initial_elasticity = None

        # Save the initial displacement and set the cell-interior block to zero initial velocity.
        u_h = fem.Function(U, name="displacement")
        interpolation_points = U.element.interpolation_points
        u_h.interpolate(fem.Expression(state_components[1], interpolation_points))
        u_h.x.scatter_forward()
        for cell in range(domain.topology.index_map(domain.topology.dim).size_local):
            velocity_dofs = E.dofmap.cell_dofs(cell)[LOCAL_STRESS_DIMENSION:]
            elastic_state.x.array[velocity_dofs] = 0.0
        elastic_state.x.scatter_forward()
        # Restore all initial coefficients, including ghost entries, on this fixed mesh.
        self._initial_values = tuple(field.x.array.copy() for field in (m_n, elastic_state, u_h))

        previous_components = ufl.split(previous_state)
        sigma_n, velocity_n = stress_tensor(state_components, E), state_components[1]
        sigma_previous = stress_tensor(previous_components, E)
        velocity_previous = previous_components[1]
        velocity = trial[1]
        a_cn = (ufl.inner(data.compliance(sigma), tau)
                + 0.5 * dt * ufl.inner(ufl.div(tau), velocity)
                + data.eta * ufl.inner(velocity, w)
                - 0.5 * dt * ufl.inner(ufl.div(sigma), w)) * dx
        magnetic_load = -ufl.inner(data.magnetostrain(m_accepted), tau) * dx
        elasticity = _FixedMatrixProblem(
            a_cn, magnetic_load, initial_load=initial_load, u=elastic_state,
            petsc_options=elasticity_options.copy(),
            petsc_options_prefix=prefix + "el_cn_",
        )
        self.displacement_increment = fem.Function(U)
        self.increment_expression = fem.Expression(
            0.5 * dt * (velocity_previous + velocity_n), interpolation_points)
        # Use equilibrium stress for both initial states and extrapolate on later steps.
        sigma_hat = 2 * sigma_n - sigma_previous

        mixed_first, mixed_second = fem.Function(W), fem.Function(W)
        # m_first and m_second are the magnetic components of the two stage solutions.
        m_first, m_second = mixed_first.sub(0), mixed_second.sub(0)
        trial_m, trial_h = ufl.TrialFunctions(W)
        test_m, test_h = ufl.TestFunctions(W)

        # Stage 1 uses m_n for the cross product and extrapolated m_hat and sigma_hat for the load.
        a_first = (ufl.inner(trial_m, test_m) / dt * dx_mass
                   + ufl.inner(ufl.cross(m_n, trial_h), test_m) * dx_mass
                   + data.alpha * ufl.inner(ufl.cross(m_n, ufl.cross(m_n, trial_h)), test_m) * dx_mass
                   + ufl.inner(trial_h, test_h) * dx_mass
                   + data.A_ex * ufl.inner(ufl.grad(trial_m), ufl.grad(test_h)) * dx)
        L_first = (ufl.inner(m_n, test_m) / dt * dx_mass
                   + ufl.inner(sigma_hat, derivative_magnetostrain(m_hat, test_h)) * dx)
        # Stage 2 uses the projected first stage for the cross product and raw m_first for exchange.
        # The stage 2 magnetoelastic load uses m_n and sigma_n.
        a_second = (ufl.inner(trial_m, test_m) / dt * dx_mass
                    + 0.5 * ufl.inner(ufl.cross(m_first_projected, trial_h), test_m) * dx_mass
                    + 0.5 * data.alpha * ufl.inner(
                        ufl.cross(m_first_projected, ufl.cross(m_first_projected, trial_h)), test_m) * dx_mass
                    + ufl.inner(trial_h, test_h) * dx_mass
                    + 2.0 * data.A_ex * ufl.inner(ufl.grad(trial_m), ufl.grad(test_h)) * dx)
        L_second = (ufl.inner(m_n, test_m) / dt * dx_mass
                    + ufl.inner(sigma_n, derivative_magnetostrain(m_n, test_h)) * dx
                    + data.A_ex * ufl.inner(ufl.grad(m_first), ufl.grad(test_h)) * dx)
        magnetic = _MagneticStages(
            a_first, L_first, a_second, L_second,
            outputs=(mixed_first, mixed_second), petsc_options=magnetic_options.copy(),
            petsc_options_prefix=prefix + "magnetic_",
        )
        self.combination = fem.Expression(
            m_second + 0.5 * (m_first - m_n), V.element.interpolation_points)
        self.V, self.E, self.W = V, E, W
        self.dx, self.dt = dx, dt
        self.m_n, self.m_previous = m_n, m_previous
        self.m_hat, self.m_first_projected = m_hat, m_first_projected
        self.m_raw, self.m_accepted = m_raw, m_accepted
        self.elastic_state, self.previous_state = elastic_state, previous_state
        self.u_h = u_h
        self.m_first, self.m_second = m_first, m_second
        self.magnetic, self.elasticity = magnetic, elasticity
        self._fields = (m_n, m_previous, m_hat, m_first_projected, m_raw,
                        m_accepted, elastic_state, previous_state, mixed_first, mixed_second)
        self._closed = False
        self._elasticity_dt = None
        self.runs = 0

    def solve(self, T, num_steps, *, compact_output=False):
        """Restore the initial fields and reuse the CN matrix at a fixed time step."""
        if self._closed:
            raise RuntimeError("This PRK2 solver has been closed")
        if num_steps <= 0 or T <= 0:
            raise ValueError("T and num_steps must be positive")
        dt = T / num_steps
        if dt != self._elasticity_dt:
            self.elasticity.invalidate_matrix()
            self._elasticity_dt = dt
        self.dt.value = PETSc.ScalarType(dt)
        V, E = self.V, self.E
        dx = self.dx
        m_n, m_previous = self.m_n, self.m_previous
        m_hat, m_first_projected = self.m_hat, self.m_first_projected
        m_raw, m_accepted = self.m_raw, self.m_accepted
        elastic_state, previous_state = self.elastic_state, self.previous_state
        u_h, displacement_increment = self.u_h, self.displacement_increment
        m_first, m_second = self.m_first, self.m_second
        magnetic, elasticity = self.magnetic, self.elasticity
        for field in self._fields:
            field.x.array.fill(0.0)
        for problem in (magnetic, elasticity):
            with problem.x.localForm() as local:
                local.set(0.0)
        for field, values in zip((m_n, elastic_state, u_h), self._initial_values, strict=True):
            field.x.array[:] = values
        elasticity.reset_load()
        m_previous.x.array[:] = m_n.x.array
        m_previous.x.scatter_forward()
        m_accepted.x.array[:] = m_n.x.array
        m_accepted.x.scatter_forward()
        previous_state.x.array[:] = elastic_state.x.array
        previous_state.x.scatter_forward()
        history = []
        # Step zero is backward Euler. Subsequent steps use both PRK2 stages.
        for step in range(num_steps):
            if step == 0:
                # The backward Euler load uses the initial magnetization.
                m_hat.x.array[:] = m_n.x.array
                m_hat.x.scatter_forward()
            else:
                # Extrapolate and normalize at the nodes.
                m_hat.x.array[:] = 2 * m_n.x.array - m_previous.x.array
                normalize(m_hat)
            magnetic.solve(0)
            
            if step == 0:
                m_raw.interpolate(m_first)
                m_raw.x.scatter_forward()
            else:
                m_first_projected.interpolate(m_first)
                normalize(m_first_projected)
                magnetic.solve(1)
                # Combine the second stage with the unprojected first stage before the final projection.
                m_raw.interpolate(self.combination)
                m_raw.x.scatter_forward()
            m_accepted.x.array[:] = m_raw.x.array
            m_accepted.x.scatter_forward()
            normalize(m_accepted)

            # Advance mechanics with the new magnetization and recover displacement from endpoint velocities.
            previous_state.x.array[:] = elastic_state.x.array
            previous_state.x.scatter_forward()
            elasticity.solve(previous_state)
            displacement_increment.interpolate(self.increment_expression)
            u_h.x.array[:] += displacement_increment.x.array
            u_h.x.scatter_forward()

            # Preserve the previous magnetization before the update.
            m_previous.x.array[:] = m_n.x.array
            m_previous.x.scatter_forward()
            m_n.x.array[:] = m_accepted.x.array
            m_n.x.scatter_forward()

            # Store the accepted time level.
            history.append(m_n.copy())
        # Space scans keep exact DG endpoint fields, releasing the native elastic map.
        # Time scans retain native snapshots and share the one fixed-mesh map.
        elastic_snapshot = elastic_state if compact_output else elastic_state.copy()
        snapshot_components = ufl.split(elastic_snapshot)
        sigma_result = stress_tensor(snapshot_components, E)
        v_result = snapshot_components[1]
        sigma_components = None
        if compact_output:
            sigma_components = _interpolate_dg(
                _symmetric_components(sigma_result), V.mesh, 4, (6,))
            sigma_result = _symmetric_tensor(sigma_components)
            v_result = _interpolate_dg(v_result, V.mesh, 1, (3,))
        u_result = _interpolate_dg(u_h, V.mesh, 1, (3,)) if compact_output else u_h.copy()
        self.runs += 1
        return {
            "V": V,
            "dx": dx,
            "m": history[-1],
            "sigma": sigma_result,
            "u": u_result,
            "v": v_result,
            "sigma_components": sigma_components,
            "history": history,
            "dt": dt,
            "num_steps": num_steps,
            "magnetic_dofs": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
            "elastic_dofs": E.dofmap.index_map.size_global * E.dofmap.index_map_bs,
            "mechanics_ksp_type": elasticity.solver.getType(),
            "mechanics_pc_type": elasticity.solver.getPC().getType(),
        }


    def close(self):
        # Drop forms, expressions and native fields as well as PETSc workspaces.
        self.magnetic = self.elasticity = None
        self.combination = self.increment_expression = None
        self._fields = ()
        self._initial_values = ()
        self.E = self.W = None
        self.elastic_state = self.previous_state = None
        self.u_h = self.displacement_increment = None
        self.m_first = self.m_second = None
        self.m_n = self.m_previous = None
        self.m_hat = self.m_first_projected = None
        self.m_raw = self.m_accepted = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def solve(domain, T, num_steps, quadrature_degree=8, *, magnetic_options, elasticity_options,
          compact_output=False):
    """One-run interface; compact_output releases the native elastic map after solving."""
    with PRK2Solver(domain, quadrature_degree=quadrature_degree,
                    magnetic_options=magnetic_options, elasticity_options=elasticity_options) as solver:
        return solver.solve(T, num_steps, compact_output=compact_output)


def space_self_errors(coarse, fine):
    """Keep both fields in the original cell-interior DG comparison spaces."""
    domain, coarse_domain = fine["V"].mesh, coarse["V"].mesh
    comm, dx = domain.comm, fine["dx"]
    cells = np.arange(domain.topology.index_map(domain.topology.dim).size_local, dtype=np.int32)
    local_endpoint = []
    for name, degree, shape in (("m", 1, (3,)), ("sigma", 4, (6,)), ("u", 1, (3,))):
        element = basix.ufl.element(
            "Lagrange", domain.basix_cell(), degree, shape=shape,
            discontinuous=True, lagrange_variant=basix.LagrangeVariant.gl_warped)
        space = fem.functionspace(domain, element)
        source = coarse.get("sigma_components") if name == "sigma" else None
        if source is None:
            coarse_space = fem.functionspace(coarse_domain, element)
            source = fem.Function(coarse_space)
            expression = _symmetric_components(coarse[name]) if name == "sigma" else coarse[name]
            source.interpolate(fem.Expression(expression, coarse_space.element.interpolation_points))
            source.x.scatter_forward()
        left = fem.Function(space)
        interpolation_data = fem.create_interpolation_data(space, source.function_space, cells)
        left.interpolate_nonmatching(source, cells, interpolation_data)
        left.x.scatter_forward()
        right = fine.get("sigma_components") if name == "sigma" else None
        if right is None:
            right = fem.Function(space)
            expression = _symmetric_components(fine[name]) if name == "sigma" else fine[name]
            right.interpolate(fem.Expression(expression, space.element.interpolation_points))
            right.x.scatter_forward()
        difference = _symmetric_tensor(left - right) if name == "sigma" else left - right
        l2_form = fem.form(ufl.inner(difference, difference) * dx)
        local_endpoint.append(fem.assemble_scalar(l2_form))
        if name == "m":
            gradient = ufl.grad(difference)
            gradient_form = fem.form(ufl.inner(gradient, gradient) * dx)
            local_endpoint.append(fem.assemble_scalar(gradient_form))
            magnetic_transfer = source, left, right, interpolation_data
            magnetic_forms = l2_form, gradient_form
    local_endpoint = np.asarray(local_endpoint, dtype=np.float64)
    endpoint = np.empty_like(local_endpoint)
    comm.Allreduce(local_endpoint, endpoint, op=MPI.SUM)
    m_l2, m_gradient, sigma_l2, u_l2 = np.maximum(endpoint, 0.0)
    values = {"m_L2": np.sqrt(m_l2), "m_H1": np.sqrt(m_l2 + m_gradient),
              "sigma_L2": np.sqrt(sigma_l2), "u_L2": np.sqrt(u_l2)}

    source, left, right, interpolation_data = magnetic_transfer
    l2_form, gradient_form = magnetic_forms
    local, global_values = np.empty(2), np.empty(2)
    accumulated_h1 = maximum_l2 = 0.0
    for coarse_m, fine_m in zip(coarse["history"], fine["history"]):
        source.interpolate(coarse_m)
        source.x.scatter_forward()
        left.interpolate_nonmatching(source, cells, interpolation_data)
        left.x.scatter_forward()
        right.interpolate(fine_m)
        right.x.scatter_forward()
        local[:] = fem.assemble_scalar(l2_form), fem.assemble_scalar(gradient_form)
        comm.Allreduce(local, global_values, op=MPI.SUM)
        l2_squared, gradient_squared = np.maximum(global_values, 0.0)
        accumulated_h1 += coarse["dt"] * (l2_squared + gradient_squared)
        maximum_l2 = max(maximum_l2, l2_squared)
    values.update(L2H1=np.sqrt(accumulated_h1), LinfL2=np.sqrt(maximum_l2))
    return values


def time_self_errors(coarse, fine):
    """Compare the same coarse nodes, reusing mutable coefficient fields."""
    if (fine["num_steps"] != 2 * coarse["num_steps"]
            or not np.isclose(coarse["dt"], 2*fine["dt"], rtol=1e-12, atol=0)
            or len(coarse["history"]) != coarse["num_steps"]
            or len(fine["history"]) != fine["num_steps"]):
        raise ValueError("Temporal norms require a twofold time refinement and complete histories")
    comm, dx = coarse["V"].mesh.comm, coarse["dx"]
    difference = coarse["m"] - fine["m"]
    gradient = ufl.grad(difference)
    sigma_difference = coarse["sigma"] - fine["sigma"]
    u_difference = coarse["u"] - fine["u"]
    local = np.array([
        fem.assemble_scalar(fem.form(ufl.inner(difference, difference) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(gradient, gradient) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(sigma_difference, sigma_difference) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(u_difference, u_difference) * dx)),
    ], dtype=np.float64)
    endpoint = np.empty_like(local)
    comm.Allreduce(local, endpoint, op=MPI.SUM)
    m_l2, m_gradient, sigma_l2, u_l2 = np.maximum(endpoint, 0.0)
    values = {"m_L2": np.sqrt(m_l2), "m_H1": np.sqrt(m_l2 + m_gradient),
              "sigma_L2": np.sqrt(sigma_l2), "u_L2": np.sqrt(u_l2)}

    coarse_work, fine_work = fem.Function(coarse["V"]), fem.Function(fine["V"])
    difference = coarse_work - fine_work
    gradient = ufl.grad(difference)
    l2_form = fem.form(ufl.inner(difference, difference) * dx)
    gradient_form = fem.form(ufl.inner(gradient, gradient) * dx)
    local, global_values = np.empty(2), np.empty(2)
    accumulated_h1 = maximum_l2 = 0.0
    for j, coarse_m in enumerate(coarse["history"], start=1):
        coarse_work.x.array[:] = coarse_m.x.array
        coarse_work.x.scatter_forward()
        fine_work.x.array[:] = fine["history"][2*j-1].x.array
        fine_work.x.scatter_forward()
        local[:] = fem.assemble_scalar(l2_form), fem.assemble_scalar(gradient_form)
        comm.Allreduce(local, global_values, op=MPI.SUM)
        l2_squared, gradient_squared = np.maximum(global_values, 0.0)
        accumulated_h1 += l2_squared + gradient_squared
        maximum_l2 = max(maximum_l2, l2_squared)
    values.update(L2H1=np.sqrt(coarse["dt"] * accumulated_h1), LinfL2=np.sqrt(maximum_l2))
    return values
