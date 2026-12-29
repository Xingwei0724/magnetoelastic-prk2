"""Solve the field or traction scan with the shared Hu PRK2-CN solver."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
from types import SimpleNamespace
import argparse
import csv
import hashlib
import json

import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from petsc4py import PETSc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from parameters import (CELLS, STEPS, TIME_NS, SAMPLE_EVERY, METHOD, QUADRATURE,
                        MU0, MS, ALPHA, DENSITY, S0, ELL, TIME_SCALE, ETA, MU, LAM,
                        KAPPA, MU_PA, LAM_PA, FIELDS, TRACTIONS_PA, TRACTION_PENALTY,
                        QUICK_CELLS, QUICK_STEPS)
from prk2_optimized import PRK2Solver
from initial_magnetization import m0
from field_output import FieldOutput

DIRECT = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
          "mat_mumps_icntl_14": 100, "mat_mumps_icntl_23": 4000,
          "ksp_error_if_not_converged": True}
MAGNETIC = {**DIRECT, "ksp_type": "gmres", "ksp_rtol": 5e-12, "ksp_atol": 1e-14,
            "ksp_max_it": 150, "ksp_reuse_preconditioner": True}


def make_model(kappa=KAPPA):
    def strain(m):
        return kappa*(ufl.outer(m, m)-ufl.inner(m, m)*ufl.Identity(3)/3)
    def compliance(s):
        return (s-LAM*ufl.tr(s)*ufl.Identity(3)/(2*MU+3*LAM))/(2*MU)
    return SimpleNamespace(A_ex=1., alpha=ALPHA, mu=MU, lam=LAM, kappa=kappa, eta=ETA,
                           m0=m0, magnetostrain=strain, compliance=compliance)


def write_txt(path, records, settings, complete):
    if MPI.COMM_WORLD.rank:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), HERE/"initial_magnetization.py", HERE/"field_output.py",
               HERE/"parameters.py", ROOT/"src/solvers/cuboid/prk2_optimized.py",
               ROOT/"src/elements/hu_k2_cuboid.py", ROOT/"src/elements/hu_k2_cuboid_hand_layout.py"]
    settings = {**settings, "complete": complete, "data_origin": "computed",
                "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sources}}
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# "+json.dumps(settings, sort_keys=True)+"\n")
        stream.write("# m and u: dimensionless volume averages; time_ns: ns.\n")
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


class MeanValues:
    def __init__(self, domain, method, steps, sample, displacement):
        self.comm, self.method, self.steps, self.sample = domain.comm, method, steps, sample
        self.displacement = displacement
        self.dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": QUADRATURE})
        self.volume = domain.comm.allreduce(float(fem.assemble_scalar(fem.form(1*self.dx))), MPI.SUM)
        self.max_defect = 0.
        self.forms, self.case, self.records = None, {}, []

    def set_case(self, **case):
        self.case, self.records = case, []

    def __call__(self, step, time, m, _state):
        lengths = np.linalg.norm(m.x.array.reshape(-1, 3), axis=1)
        if not np.all(np.isfinite(lengths)):
            raise FloatingPointError("Non-finite magnetization")
        self.max_defect = max(self.max_defect, float(np.max(abs(lengths - 1.), initial=0.)))
        if step % 50 == 0 and self.comm.rank == 0:
            print(f"{self.case}: step {step}/{self.steps}", flush=True)
        if step not in (0, self.steps) and step % self.sample:
            return
        if self.forms is None:
            fields = [m[i] for i in range(3)] + [self.displacement[i] for i in range(3)]
            self.forms = [fem.form(value*self.dx) for value in fields]
        values = [self.comm.allreduce(float(fem.assemble_scalar(form)), MPI.SUM)/self.volume
                  for form in self.forms]
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("Non-finite mean response")
        row = dict(method=self.method, **self.case, step=step, time_ns=time/TIME_SCALE*1e9)
        row.update(zip(("m_x", "m_y", "m_z", "u_x", "u_y", "u_z"), values))
        self.records.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("direct", "inverse_transverse"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    base = args.data.resolve()
    if base.is_relative_to(ROOT/"reference_data"):
        raise ValueError("Reference data are read-only")
    zero_field = args.experiment == "inverse_transverse"
    steps = QUICK_STEPS if args.quick else STEPS
    cells = QUICK_CELLS if args.quick else CELLS
    time_ns = TIME_NS * steps / STEPS
    sample = 1 if args.quick else SAMPLE_EVERY
    out = base/(args.experiment+".txt")
    if out.exists():
        raise FileExistsError(out)
    domain = mesh.create_box(MPI.COMM_WORLD, [np.zeros(3), np.array([20., 6., 6.])],
                             cells, cell_type=mesh.CellType.hexahedron)
    domain.topology.create_connectivity(2, 3)
    exterior = mesh.exterior_facet_indices(domain.topology)
    clamp = mesh.locate_entities_boundary(domain, 2, lambda x: np.isclose(x[0], 0))
    tip = mesh.locate_entities_boundary(domain, 2, lambda x: np.isclose(x[0], 20))
    free = np.setdiff1d(exterior, clamp).astype(np.int32)
    body = fem.Constant(domain, np.array([0., 0., -DENSITY*9.81*ELL/S0], dtype=PETSc.ScalarType))
    settings = dict(experiment=args.experiment, cells=list(cells), steps=steps, time_ns=time_ns,
                    sample_every=sample, method=METHOD, mpi_size=domain.comm.size,
                    geometry=[20, 6, 6], clamp="x=0", m0=[1, 0, 0], ell_ex_m=float(ELL),
                    stress_scale_Pa=S0, alpha=ALPHA, mu_Pa=MU_PA, lambda_Pa=LAM_PA, kappa=KAPPA, eta=ETA,
                    quadrature_degree=QUADRATURE, magnetic_space="Q1/GLL",
                    magnetic_options=MAGNETIC, elasticity_options=DIRECT)
    if zero_field:
        settings.update(tractions_Pa=TRACTIONS_PA, field=0., loaded_face="x=20",
                        load_direction="y", traction_penalty=TRACTION_PENALTY,
                        initial_displacement="equilibrium")
    else:
        settings.update(fields=FIELDS, traction_Pa=0., field_direction="y")
    folder = "inverse_fields" if zero_field else "direct_fields"
    snapshots = FieldOutput(base/folder, domain, settings, TIME_SCALE)
    field = fem.Constant(domain, np.zeros(3, dtype=PETSc.ScalarType))

    def bcs(space):
        facets = np.setdiff1d(free, tip).astype(np.int32) if zero_field else free
        dofs = fem.locate_dofs_topological(space, 2, facets, remote=True)
        return [fem.dirichletbc(fem.Function(space), dofs)]

    records = []
    settings["max_nodal_length_error"] = 0.

    def run_case(solver, **load):
        observer = MeanValues(domain, METHOD, steps, sample, solver.u_h)
        observer.set_case(**load)
        solver.solve(TIME_SCALE*time_ns*1e-9, steps,
                     step_observer=snapshots.observe_case(solver, observer))
        records.extend(observer.records)
        defect = domain.comm.allreduce(observer.max_defect, MPI.MAX)
        if defect > 1e-12:
            raise ArithmeticError(f"Nodal unit constraint violated by {defect}")
        settings["max_nodal_length_error"] = max(settings["max_nodal_length_error"], defect)
        write_txt(out, records, settings, False)

    common = dict(quadrature_degree=QUADRATURE, elasticity_backend=METHOD,
                  elasticity_bcs=bcs, body_force=body, initial_body_force=body,
                  magnetic_options=MAGNETIC, elasticity_options=DIRECT,
                  applied_field_first=field, applied_field_second=field)
    if zero_field:
        tags = mesh.meshtags(domain, 2, np.sort(tip), np.full(len(tip), 2, dtype=np.int32))
        ds = ufl.Measure("ds", domain=domain, subdomain_data=tags,
                         metadata={"quadrature_degree": QUADRATURE})
        target = fem.Constant(domain, np.zeros(3, dtype=PETSc.ScalarType))
        for pressure in TRACTIONS_PA:
            target.value[:] = (0., pressure/S0, 0.)
            force = domain.comm.allreduce(float(fem.assemble_scalar(fem.form(target[1]*ds(2)))), MPI.SUM)
            if abs(force/36*S0-pressure) > 5e-10*max(1., abs(pressure)):
                raise ArithmeticError("Uniform end traction has the wrong resultant")
            with PRK2Solver(domain, model=make_model(), surface_traction=target,
                            surface_measure=ds(2), weak_traction_penalty=TRACTION_PENALTY,
                            **common) as solver:
                run_case(solver, traction_Pa=pressure)
    else:
        with PRK2Solver(domain, model=make_model(), **common) as solver:
            for value in FIELDS:
                field.value[:] = (0., value, 0.)
                run_case(solver, field_mT=MU0*MS*value*1e3)
    write_txt(out, records, settings, True)


if __name__ == "__main__":
    main()
