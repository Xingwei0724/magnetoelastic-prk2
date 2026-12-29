"""FEniCSx hexahedral Q1/GLL PRK2--CN with Hu or Q2 mechanics."""
import os
from itertools import count
from pathlib import Path
import sys

# Set thread counts before importing DOLFINx and NumPy, also for direct imports.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import basix.ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import (LinearProblem, apply_lifting, assemble_matrix,
                               assemble_vector, assign, set_bc)
from petsc4py import PETSc
import numpy as np
import ufl
from mpi4py import MPI

import initial_data as data

element_dir = Path(__file__).resolve().parents[2] / "elements"
sys.path.insert(0, str(element_dir))
from hu_k2_cuboid import (LOCAL_STRESS_DIMENSION,
                         create_hu_k2_displacement_space,
                         create_hu_k2_function_space)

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


def derivative_magnetostrain(m, v, model=None):
    model = data if model is None else model
    # Derivative of the trace-free magnetostrain at m in direction v.
    return model.kappa * (ufl.outer(m, v) + ufl.outer(v, m)
                        - 2 * ufl.inner(m, v) * ufl.Identity(3) / 3)


def stress_tensor(components):
    # Six symmetric stress components and one vector field define the cuboid mixed element.
    s11, s22, s33, s12, s13, s23 = components[:6]
    return ufl.as_tensor(((s11, s12, s13), (s12, s22, s23), (s13, s23, s33)))


def stiffness(strain, model):
    return 2 * model.mu * strain + model.lam * ufl.tr(strain) * ufl.Identity(3)


class _FixedMatrixProblem(LinearProblem):
    """Reuse the assembled elastic operator until it is invalidated."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.matrix_assemblies = 0
        self.solve_calls = 0
        self._matrix_ready = False

    def invalidate_matrix(self):
        self._matrix_ready = False
        # Refresh the preconditioner or numerical factorization if matrix entries change.
        self.solver.getPC().setReusePreconditioner(False)

    def solve(self):
        if not self._matrix_ready:
            result = super().solve()
            self._matrix_ready = True
            self.matrix_assemblies += 1
        else:
            # Reuse the matrix for fixed time steps and reassemble the right-hand side.
            with self.b.localForm() as local:
                local.set(0.0)
            assemble_vector(self.b, self.L)
            if self.bcs:
                apply_lifting(self.b, [self.a], bcs=[self.bcs])
            self.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            if self.bcs:
                set_bc(self.b, self.bcs)
            self.solver.solve(self.b, self.x)
            self.x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            assign(self.x, self.u)
            result = self.u
        self.solve_calls += 1
        return result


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
    """Reusable PRK2--CN solver with Hu or Q2 mechanics and homogeneous essential BCs."""

    def __init__(self, domain, quadrature_degree=8, *, magnetic_options, elasticity_options,
                 elasticity_backend="hu", body_force=None, applied_field_first=None,
                 applied_field_second=None, model=None, elasticity_bcs=None,
                 surface_traction=None, surface_measure=None,
                 weak_traction_penalty=None, initial_body_force=None, initial_velocity=None,
                 zero_initial_displacement=False):
        """Use body_force as the CN average and initial_body_force for the static projection.

        Surface traction is fixed for the trajectory and its initial equilibrium.
        With zero_initial_displacement, initialize stress at zero displacement.
        """
        model = data if model is None else model
        if elasticity_backend not in ("hu", "q2"):
            raise ValueError("elasticity_backend must be 'hu' or 'q2'")
        is_hu = elasticity_backend == "hu"
        if (surface_traction is None) != (surface_measure is None):
            raise ValueError("Surface traction requires both a load and a surface measure")
        if weak_traction_penalty is not None and (
                not is_hu or surface_traction is None or weak_traction_penalty <= 0):
            raise ValueError("Weak Hu traction requires a load, measure and positive penalty")
        if is_hu and surface_traction is not None and weak_traction_penalty is None:
            raise ValueError("Prescribed Hu surface traction requires a weak traction penalty")
        self.model = model
        if quadrature_degree < 6:
            raise ValueError("The Hu-k2 stress products require degree-six integration")
        dt = fem.Constant(domain, PETSc.ScalarType(1.0))
        # Use Q1 for both magnetization m and the auxiliary field H.
        element = basix.ufl.element("Q", domain.basix_cell(), 1, shape=(3,))
        V = fem.functionspace(domain, element)
        if is_hu:
            E = create_hu_k2_function_space(domain)
            U = create_hu_k2_displacement_space(domain)
        else:
            E = U = fem.functionspace(domain, basix.ufl.element("Q", domain.basix_cell(), 2, shape=(3,)))
        self.elasticity_backend = elasticity_backend
        W = fem.functionspace(domain, basix.ufl.mixed_element([element, element]))
        # Use GLL for the exchange gradient and standard dx for magnetoelasticity and error norms.
        dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": quadrature_degree})
        dx_mass = ufl.Measure("dx", domain=domain,
                              metadata={"quadrature_rule": "GLL", "quadrature_degree": 1})
        prefix = f"hex_optimized_{next(_prefix_ids)}_"
        # Solve the initial equilibrium once and reuse the coefficients on restart.
        m_n = fem.Function(V, name="accepted_m")
        m_n.interpolate(model.m0)
        normalize(m_n)
        m_previous = fem.Function(V)
        m_hat, m_first_projected, m_raw, m_accepted = (fem.Function(V) for _ in range(4))
        elastic_state = fem.Function(E, name="elastic_state")
        previous_state = fem.Function(E)
        u_h = fem.Function(U, name="displacement")
        u_previous = None
        bcs = None
        if is_hu:
            trial, test = ufl.TrialFunctions(E), ufl.TestFunctions(E)
            sigma, velocity = stress_tensor(trial), trial[6]
            tau, w = stress_tensor(test), test[6]
            a_initial = (ufl.inner(model.compliance(sigma), tau)
                         + ufl.inner(velocity, ufl.div(tau))
                         + ufl.inner(ufl.div(sigma), w)) * dx
            L_initial = -ufl.inner(model.magnetostrain(m_n), tau) * dx
            if initial_body_force is not None:
                L_initial -= ufl.inner(initial_body_force, w) * dx
            if weak_traction_penalty is not None:
                normal = ufl.FacetNormal(domain)
                sigma_normal, tau_normal = sigma * normal, tau * normal
                weight = ufl.CellDiameter(domain) / (2 * model.mu * weak_traction_penalty)
                a_initial += (-ufl.inner(velocity, tau_normal) - ufl.inner(sigma_normal, w)
                              + weight * ufl.inner(sigma_normal, tau_normal)) * surface_measure
                L_initial += (-ufl.inner(surface_traction, w)
                              + weight * ufl.inner(surface_traction, tau_normal)) * surface_measure
            initial_state = elastic_state
        else:
            velocity, w = ufl.TrialFunction(E), ufl.TestFunction(E)
            strain_w = ufl.sym(ufl.grad(w))
            stiffness_form = ufl.inner(stiffness(ufl.sym(ufl.grad(velocity)), model), strain_w)
            a_initial = stiffness_form * dx
            L_initial = ufl.inner(stiffness(model.magnetostrain(m_n), model), strain_w) * dx
            if initial_body_force is not None:
                L_initial += ufl.inner(initial_body_force, w) * dx
            if surface_traction is not None:
                L_initial += ufl.inner(surface_traction, w) * surface_measure
            if elasticity_bcs is None:
                fdim = domain.topology.dim - 1
                facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.ones(x.shape[1], dtype=bool))
                dofs = fem.locate_dofs_topological(E, fdim, facets)
                bcs = [fem.dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), dofs, E)]
            initial_state = u_h
        if elasticity_bcs is not None:
            bcs = elasticity_bcs(E) if callable(elasticity_bcs) else elasticity_bcs
        initial_bcs = bcs
        if is_hu and zero_initial_displacement:
            # Fix the displacement block so only the Hu constitutive equation
            # and its original traction penalty determine the initial stress.
            cells = domain.topology.index_map(domain.topology.dim)
            displacement_dofs = np.unique([
                E.dofmap.cell_dofs(cell)[LOCAL_STRESS_DIMENSION:]
                for cell in range(cells.size_local + cells.num_ghosts)
            ]).astype(np.int32, copy=False)
            zero_displacement = fem.dirichletbc(fem.Function(E), displacement_dofs)
            initial_bcs = [*(bcs or ()), zero_displacement]
        if is_hu or not zero_initial_displacement:
            # A zero initial load still needs the test space of the mixed problem.
            if not L_initial.arguments():
                L_initial = ufl.ZeroBaseForm(a_initial.arguments()[:1])
            initial_elasticity = LinearProblem(
                a_initial, L_initial, u=initial_state, bcs=initial_bcs,
                petsc_options=elasticity_options.copy(), petsc_options_prefix=prefix + "el_initial_",
            )
            initial_elasticity.solve()
            # Release the static factorization before constructing the CN solver.
            initial_elasticity = None

        interpolation_points = U.element.interpolation_points
        self.displacement_increment = fem.Function(U)
        velocity_initial = self.displacement_increment if is_hu else elastic_state
        if initial_velocity is not None:
            velocity_initial.interpolate(fem.Expression(initial_velocity, interpolation_points))
        if is_hu:
            state_components = ufl.split(elastic_state)
            u_h.interpolate(fem.Expression(state_components[6], interpolation_points))
            # Local vector degrees of freedom have the same ordering in both spaces.
            for cell in range(domain.topology.index_map(domain.topology.dim).size_local):
                velocity_dofs = E.dofmap.cell_dofs(cell)[LOCAL_STRESS_DIMENSION:]
                elastic_state.x.array[velocity_dofs] = velocity_initial.x.array[U.dofmap.cell_dofs(cell)]
        else:
            for bc in bcs or ():
                bc.set(elastic_state.x.array)
        u_h.x.scatter_forward()
        elastic_state.x.scatter_forward()
        # Retain initial coefficients including ghost entries.
        self._initial_values = tuple(field.x.array.copy() for field in (m_n, elastic_state, u_h))

        if is_hu:
            previous_components = ufl.split(previous_state)
            sigma_n, velocity_n = stress_tensor(state_components), state_components[6]
            sigma_previous = stress_tensor(previous_components)
            velocity_previous = previous_components[6]
            # Both CN equations are scaled by dt. The right-hand side uses the change in magnetostrain.
            strain_increment = model.magnetostrain(m_accepted) - model.magnetostrain(m_n)
            a_cn = (ufl.inner(model.compliance(sigma), tau)
                    + 0.5 * dt * ufl.inner(ufl.div(tau), velocity)
                    + model.eta * ufl.inner(velocity, w)
                    - 0.5 * dt * ufl.inner(ufl.div(sigma), w)) * dx
            L_cn = (ufl.inner(model.compliance(sigma_previous), tau)
                    - 0.5 * dt * ufl.inner(ufl.div(tau), velocity_previous)
                    - ufl.inner(strain_increment, tau)
                    + model.eta * ufl.inner(velocity_previous, w)
                    + 0.5 * dt * ufl.inner(ufl.div(sigma_previous), w)) * dx
            if weak_traction_penalty is not None:
                previous_normal = sigma_previous * normal
                # Nitsche coupling uses endpoint averages. The penalty uses the stress increment,
                # since the prescribed surface traction is constant.
                a_cn += (-0.5 * dt * ufl.inner(velocity, tau_normal)
                         + 0.5 * dt * ufl.inner(sigma_normal, w)
                         + weight * ufl.inner(sigma_normal, tau_normal)) * surface_measure
                L_cn += (0.5 * dt * ufl.inner(velocity_previous, tau_normal)
                         - 0.5 * dt * ufl.inner(previous_normal, w)
                         + weight * ufl.inner(previous_normal, tau_normal)) * surface_measure
        else:
            velocity_n, velocity_previous = elastic_state, previous_state
            u_previous = fem.Function(U)
            strain_n = ufl.sym(ufl.grad(u_h))
            strain_previous = ufl.sym(ufl.grad(u_previous))
            sigma_n = stiffness(strain_n - model.magnetostrain(m_n), model)
            sigma_previous = stiffness(strain_previous - model.magnetostrain(m_previous), model)
            # Eliminate displacement using the trapezoidal rule and solve for the new velocity.
            strain_midpoint = strain_n + 0.25 * dt * ufl.sym(ufl.grad(velocity_previous))
            magnetostrain_midpoint = 0.5 * (model.magnetostrain(m_n) + model.magnetostrain(m_accepted))
            a_cn = (model.eta * ufl.inner(velocity, w) + 0.25 * dt**2 * stiffness_form) * dx
            L_cn = (model.eta * ufl.inner(velocity_previous, w)
                    - dt * ufl.inner(stiffness(strain_midpoint - magnetostrain_midpoint, model), strain_w)) * dx
        if body_force is not None:
            L_cn += dt * ufl.inner(body_force, w) * dx
        if surface_traction is not None:
            L_cn += dt * ufl.inner(surface_traction, w) * surface_measure
        elasticity = _FixedMatrixProblem(
            a_cn, L_cn, u=elastic_state, bcs=bcs, petsc_options=elasticity_options.copy(),
            petsc_options_prefix=prefix + "el_cn_",
        )
        # Obtain the displacement increment by trapezoidal integration of the two endpoint velocities.
        self.increment_expression = fem.Expression(
            0.5 * dt * (velocity_previous + velocity_n), interpolation_points)
        # Extrapolate from the two latest stresses, both initialized with the equilibrium stress.
        sigma_hat = 2 * sigma_n - sigma_previous

        mixed_first, mixed_second = fem.Function(W), fem.Function(W)
        # m_first and m_second are the magnetic components of the two stage solutions.
        m_first, m_second = mixed_first.sub(0), mixed_second.sub(0)
        trial_m, trial_h = ufl.TrialFunctions(W)
        test_m, test_h = ufl.TestFunctions(W)

        # Stage 1 uses m_n for the cross product and extrapolated m_hat and sigma_hat for the load.
        a_first = (ufl.inner(trial_m, test_m) / dt * dx_mass
                   + ufl.inner(ufl.cross(m_n, trial_h), test_m) * dx_mass
                   + model.alpha * ufl.inner(ufl.cross(m_n, ufl.cross(m_n, trial_h)), test_m) * dx_mass
                   + ufl.inner(trial_h, test_h) * dx_mass
                   + model.A_ex * ufl.inner(ufl.grad(trial_m), ufl.grad(test_h)) * dx_mass)
        L_first = (ufl.inner(m_n, test_m) / dt * dx_mass
                   + ufl.inner(sigma_hat, derivative_magnetostrain(m_hat, test_h, model)) * dx)
        if applied_field_first is not None:
            L_first += ufl.inner(applied_field_first, test_h) * dx
        # Stage 2 uses the projected first stage for the cross product and raw m_first for exchange.
        # The stage 2 magnetoelastic load uses m_n and sigma_n.
        a_second = (ufl.inner(trial_m, test_m) / dt * dx_mass
                    + 0.5 * ufl.inner(ufl.cross(m_first_projected, trial_h), test_m) * dx_mass
                    + 0.5 * model.alpha * ufl.inner(
                        ufl.cross(m_first_projected, ufl.cross(m_first_projected, trial_h)), test_m) * dx_mass
                    + ufl.inner(trial_h, test_h) * dx_mass
                    + 2.0 * model.A_ex * ufl.inner(ufl.grad(trial_m), ufl.grad(test_h)) * dx_mass)
        L_second = (ufl.inner(m_n, test_m) / dt * dx_mass
                    + ufl.inner(sigma_n, derivative_magnetostrain(m_n, test_h, model)) * dx
                    + model.A_ex * ufl.inner(ufl.grad(m_first), ufl.grad(test_h)) * dx_mass)
        if applied_field_second is not None:
            L_second += ufl.inner(applied_field_second, test_h) * dx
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
        self.u_h, self.u_previous = u_h, u_previous
        self.m_first, self.m_second = m_first, m_second
        self.magnetic, self.elasticity = magnetic, elasticity
        self._fields = (m_n, m_previous, m_hat, m_first_projected, m_raw,
                        m_accepted, elastic_state, previous_state, mixed_first, mixed_second)
        self._closed = False
        self._elasticity_dt = None
        self.runs = 0

    def solve(self, T, num_steps, *, compact_output=False, update_time=None,
              step_observer=None):
        """Restart from saved data. Observers receive (stress, velocity) for Hu and velocity for Q2."""
        if self._closed:
            raise RuntimeError("This PRK2 solver has been closed")
        if num_steps <= 0 or T <= 0:
            raise ValueError("T and num_steps must be positive")
        dt = T / num_steps
        # Reassemble the CN matrix after a change of dt.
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
        u_previous = self.u_previous
        m_first, m_second = self.m_first, self.m_second
        magnetic, elasticity = self.magnetic, self.elasticity
        for field in self._fields:
            field.x.array.fill(0.0)
        for problem in (magnetic, elasticity):
            with problem.x.localForm() as local:
                local.set(0.0)
        if update_time is not None:
            update_time(0.0, 0.0)
        # Restore the original coefficients in place to preserve compiled form references.
        for field, values in zip((m_n, elastic_state, u_h), self._initial_values, strict=True):
            field.x.array[:] = values
        m_previous.x.array[:] = m_n.x.array
        m_previous.x.scatter_forward()
        m_accepted.x.array[:] = m_n.x.array
        m_accepted.x.scatter_forward()
        previous_state.x.array[:] = elastic_state.x.array
        previous_state.x.scatter_forward()
        if u_previous is not None:
            u_previous.x.array[:] = u_h.x.array
            u_previous.x.scatter_forward()
        if step_observer is not None:
            step_observer(0, 0.0, m_n, elastic_state)
        history = []
        # Step zero is backward Euler. Subsequent steps use both PRK2 stages.
        for step in range(num_steps):
            if update_time is not None:
                update_time(step * dt, (step + 1) * dt)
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

            # Save the current stress for CN and displacement recovery after extrapolation.
            # Keep m_n until the magnetostrain difference has been evaluated in the CN solve.
            previous_state.x.array[:] = elastic_state.x.array
            previous_state.x.scatter_forward()
            elasticity.solve()
            if u_previous is not None:
                u_previous.x.array[:] = u_h.x.array
                u_previous.x.scatter_forward()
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
            if step_observer is not None:
                step_observer(step + 1, (step + 1) * dt, m_n, elastic_state)
        # Space scans keep exact DG endpoint fields, releasing the native elastic map.
        # Time scans retain native snapshots and share the one fixed-mesh map.
        elastic_snapshot = elastic_state if compact_output else elastic_state.copy()
        u_result = _interpolate_dg(u_h, V.mesh, 2, (3,)) if compact_output else u_h.copy()
        if self.elasticity_backend == "hu":
            snapshot_components = ufl.split(elastic_snapshot)
            sigma_result = stress_tensor(snapshot_components)
            v_result = snapshot_components[6]
        else:
            sigma_result = stiffness(
                ufl.sym(ufl.grad(u_result)) - self.model.magnetostrain(history[-1]), self.model)
            v_result = elastic_snapshot
        sigma_components = None
        if compact_output:
            sigma_components = _interpolate_dg(
                _symmetric_components(sigma_result), V.mesh, 3, (6,))
            sigma_result = _symmetric_tensor(sigma_components)
            v_result = _interpolate_dg(v_result, V.mesh, 2, (3,))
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
            "elasticity_backend": self.elasticity_backend,
            "mechanics_ksp_type": elasticity.solver.getType(),
            "mechanics_pc_type": elasticity.solver.getPC().getType(),
        }


    def close(self):
        # Drop forms, expressions and native fields as well as PETSc workspaces.
        self.magnetic = self.elasticity = None
        self.combination = self.increment_expression = None
        self.u_h = self.u_previous = self.displacement_increment = None
        self._initial_values = ()
        self._fields = ()
        self.E = self.W = None
        self.elastic_state = self.previous_state = None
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
    for name, degree, shape in (("m", 1, (3,)), ("sigma", 3, (6,)),
                                ("u", 2, (3,)), ("v", 2, (3,))):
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
    m_l2, m_gradient, sigma_l2, u_l2, v_l2 = np.maximum(endpoint, 0.0)
    values = {"m_L2": np.sqrt(m_l2), "m_H1": np.sqrt(m_l2 + m_gradient),
              "sigma_L2": np.sqrt(sigma_l2), "u_L2": np.sqrt(u_l2),
              "v_L2": np.sqrt(v_l2)}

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
    v_difference = coarse["v"] - fine["v"]
    local = np.array([
        fem.assemble_scalar(fem.form(ufl.inner(difference, difference) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(gradient, gradient) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(sigma_difference, sigma_difference) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(u_difference, u_difference) * dx)),
        fem.assemble_scalar(fem.form(ufl.inner(v_difference, v_difference) * dx)),
    ], dtype=np.float64)
    endpoint = np.empty_like(local)
    comm.Allreduce(local, endpoint, op=MPI.SUM)
    m_l2, m_gradient, sigma_l2, u_l2, v_l2 = np.maximum(endpoint, 0.0)
    values = {"m_L2": np.sqrt(m_l2), "m_H1": np.sqrt(m_l2 + m_gradient),
              "sigma_L2": np.sqrt(sigma_l2), "u_L2": np.sqrt(u_l2),
              "v_L2": np.sqrt(v_l2)}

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
