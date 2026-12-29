"""Time the manufactured case with the paper's MUMPS reuse policy."""

from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
import comparison as case
from dolfinx.fem import petsc as fem_petsc
import numpy as np

MPI, PETSc = case.MPI, case.PETSc
COMM = MPI.COMM_WORLD
BaseSolver = case.PRK2Solver
engine = sys.modules[BaseSolver.__module__]
OPERATIONS = {"assemble_matrix": "matrix", "assemble_vector": "rhs",
              "apply_lifting": "lift", "set_bc": "set_bc"}
EVENTS = {"MatLUFactorSym": "symbolic", "MatLUFactorNum": "numeric",
          "MatSolve": "backsolve", "KSPSolve": "ksp"}
def cube(n):
    return case.mesh.create_unit_cube(COMM, n, n, n, cell_type=case.mesh.CellType.hexahedron)


def measure(domain, variant, steps, label, *, lam=1.0, audit=False):
    """Use the production case, timing calls in its static and CN mechanics."""
    backend = "hu" if variant == "hu" else "q2"
    omit_zero_lift = variant != "q2_original"
    stages = {name: PETSc.Log.Stage(f"{label}_{name}") for name in ("initial", "cn")}
    duration = defaultdict(float)
    counts = defaultdict(int)
    endpoints = {}
    zero_change = 0.0
    active = None

    @contextmanager
    def phase(name):
        nonlocal active
        active = name
        start = MPI.Wtime()
        stages[name].push()
        try:
            yield
        finally:
            stages[name].pop()
            duration[name,"mechanical"] += MPI.Wtime() - start
            active = None

    def instrument(operation, function):
        def measured(*args, **kwargs):
            nonlocal zero_change
            if active is None:
                return function(*args, **kwargs)
            key = active, operation
            if operation == "lift" and omit_zero_lift:
                assert len(args) <= 3 and kwargs.get("x0") is None
                counts[active,"skipped_lift"] += 1
                if audit:
                    with args[0].localForm() as local:
                        before = local.getArray(readonly=True).copy()
                    function(*args, **kwargs)
                    with args[0].localForm() as local:
                        difference = np.max(np.abs(local.getArray(readonly=True)-before), initial=0.0)
                    zero_change = max(zero_change, float(difference))
                return None
            start = MPI.Wtime()
            result = function(*args, **kwargs)
            duration[key] += MPI.Wtime() - start
            counts[key] += 1
            return result
        return measured

    class ProbedSolver(BaseSolver):
        def __init__(self, *args, **kwargs):
            with phase("initial"):
                super().__init__(*args, **kwargs)

        def solve(self, *args, **kwargs):
            mechanics = self.elasticity
            original_solve = mechanics.solve

            def cn_step():
                with phase("cn"):
                    return original_solve()

            mechanics.solve = cn_step
            endpoints["advance_start"] = MPI.Wtime()
            try:
                result = super().solve(*args, **kwargs)
            finally:
                del mechanics.solve
            endpoints["advance_end"] = MPI.Wtime()
            endpoints["dofs"] = result["elastic_dofs"]
            endpoints["asm"] = mechanics.matrix_assemblies
            endpoints["solves"] = mechanics.solve_calls
            endpoints["ksp"] = mechanics.solver.getType()
            endpoints["pc"] = mechanics.solver.getPC().getType()
            endpoints["factor"] = mechanics.solver.getPC().getFactorSolverType()
            endpoints["fields"] = {
                name: result[name].x.array.copy() for name in ("m","u","v")
            } if backend == "q2" else {}
            return result

    replacements = []
    for module in (engine, fem_petsc):
        for symbol, operation in OPERATIONS.items():
            original = getattr(module, symbol)
            replacements.append((module, symbol, original))
            setattr(module, symbol, instrument(operation, original))

    previous_steps = case.num_steps
    case.num_steps = steps
    case.PRK2Solver = ProbedSolver
    model = case.make_model(lam)
    try:
        COMM.barrier()
        start = MPI.Wtime()
        errors = case.solve_case(domain, backend, model)
    finally:
        case.num_steps = previous_steps
        case.PRK2Solver = BaseSolver
        for module, symbol, original in replacements:
            setattr(module, symbol, original)

    mpi_max = lambda value: COMM.allreduce(value, op=MPI.MAX)
    advance_start, advance_end = endpoints["advance_start"], endpoints["advance_end"]
    row = {
        "variant": variant, "cells": domain.topology.index_map(3).size_global,
        "steps": steps, "elastic_dofs": endpoints["dofs"],
        "ksp_type": endpoints["ksp"], "pc_type": endpoints["pc"], "factor_solver": endpoints["factor"],
        "total_s": mpi_max(advance_end-start), "setup_s": mpi_max(advance_start-start),
        "advance_s": mpi_max(advance_end-advance_start),
        "matrix_assemblies": endpoints["asm"], "cn_calls": endpoints["solves"],
    }
    for name in stages:
        row[f"{name}_mechanical_s"] = mpi_max(duration[name,"mechanical"])
        for operation in OPERATIONS.values():
            row[f"{name}_{operation}_s"] = mpi_max(duration[name,operation])
            row[f"{name}_{operation}_count"] = mpi_max(counts[name,operation])
        row[f"{name}_skipped_lift"] = mpi_max(counts[name,"skipped_lift"])
        for event, key in EVENTS.items():
            stat = PETSc.Log.Event(event).getPerfInfo(stages[name])
            row[f"{name}_{key}_s"] = mpi_max(stat["time"])
            row[f"{name}_{key}_count"] = mpi_max(stat["count"])
    row.update(errors)
    assert row["matrix_assemblies"] == 1 and row["cn_calls"] == steps
    assert (row["ksp_type"], row["pc_type"], row["factor_solver"]) == ("preonly","lu","mumps")
    assert row["initial_symbolic_count"] == row["initial_numeric_count"] == 1
    assert row["cn_symbolic_count"] == row["cn_numeric_count"] == 1
    assert row["initial_backsolve_count"] == 1 and row["cn_backsolve_count"] == steps
    if audit:
        maximum = mpi_max(zero_change)
        if COMM.rank == 0:
            print("zero_lifting_audit", json.dumps({
                "variant":variant, "max_rhs_change":maximum,
                "initial_calls":row["initial_skipped_lift"], "CN_calls":row["cn_skipped_lift"],
            }), flush=True)
        assert maximum == 0.0
    return row, endpoints["fields"]


