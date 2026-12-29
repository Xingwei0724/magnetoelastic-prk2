"""Serial solver benchmark for the four PRK2 realizations."""
from contextlib import ExitStack
from functools import partial
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/solvers/magnetic"))

METHODS = ("6N", "3N", "4N", "2N")
RUN_ORDERS = (METHODS, ("4N", "2N", "6N", "3N"), ("3N", "6N", "2N", "4N"))
GRIDS = (8, 16, 32)
T, STEPS = 0.02, 10
MUMPS = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
}
STAGE_LABELS = [(1, "startup")] + [
    (step, stage) for step in range(2, STEPS + 1) for stage in ("stage1", "stage2")
]


GMRES = dict(restart=30, rtol=5e-12, atol=1e-15, max_it=600)
OPTIONS = dict(GMRES, max_it=20_000)


def compare_history(comm, result, n, reference, save_reference):
    import numpy as np
    from solver_utils import owned_nodal_values

    stages = result["stage_solutions"]
    accepted = result["accepted_solutions"]
    if len(stages) != len(STAGE_LABELS) or len(accepted) != STEPS:
        raise RuntimeError("Incomplete magnetic history")
    V = result["V"]
    # Align fields by Cartesian node IDs, independently of the local PETSc numbering.
    owned = V.dofmap.index_map.size_local
    coordinates = V.tabulate_dof_coordinates()[:owned] * n
    ijk = np.rint(coordinates).astype(int)
    if np.max(np.abs(coordinates - ijk), initial=0) > 1e-10 or np.any((ijk < 0) | (ijk > n)):
        raise RuntimeError("The magnetic nodes do not match the Cartesian grid")
    local_ids = np.ravel_multi_index(ijk.T, (n + 1,) * 3)
    # Each row holds 19 stage triples (m, H, k), then 10 accepted magnetizations.
    stage_fields = [owned_nodal_values(stage[key]) for stage in stages for key in ("m", "H", "k")]
    accepted_fields = [owned_nodal_values(step["m"]) for step in accepted]
    parts = comm.gather((local_ids, np.concatenate(stage_fields + accepted_fields, axis=1)), root=0)
    if comm.rank != 0:
        return None
    ids = np.concatenate([part[0] for part in parts])
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange((n + 1) ** 3)):
        raise RuntimeError("Missing or duplicate magnetic nodes")
    fields = np.concatenate([part[1] for part in parts], axis=0)[order]
    energy = np.asarray(result["energy_history"])
    if not np.all(np.isfinite(fields)) or not np.all(np.isfinite(energy)):
        raise RuntimeError("The solution history contains non-finite values")
    if save_reference:
        pending = reference.with_suffix(".tmp")
        with pending.open("wb") as stream:
            np.savez(stream, fields=fields, energy=energy)
        pending.replace(reference)
    with np.load(reference, allow_pickle=False) as saved:
        baseline = saved["fields"]
        energy_gap = float(np.max(np.abs(energy - saved["energy"])))

    cut = 9 * len(stages)
    shape = (-1, len(stages), 3, 3)
    reference_stages = baseline[:, :cut].reshape(shape)[:, :, 1:, :]
    compared_stages = fields[:, :cut].reshape(shape)[:, :, 1:, :]
    stage_relative = np.linalg.norm(compared_stages - reference_stages, axis=(0, 3)) / np.maximum(
        np.linalg.norm(reference_stages, axis=(0, 3)), 1e-30
    )
    reference_m = baseline[:, cut:].reshape(-1, len(accepted), 3)
    compared_m = fields[:, cut:].reshape(reference_m.shape)
    relative_m = np.linalg.norm(compared_m - reference_m, axis=(0, 2)) / np.maximum(
        np.linalg.norm(reference_m, axis=(0, 2)), 1e-30
    )
    return {
        "H": float(np.max(stage_relative[:, 0])),
        "k": float(np.max(stage_relative[:, 1])),
        "m_accepted": float(np.max(relative_m)),
        "energy_absolute": energy_gap,
    }


def physical_initial_guess(A, method, columns, M, K, mass, m_start, xi, m_ex, vartheta, A_ex):
    """Encode the same stage state m=m_start and k=0 in each system's unknowns."""
    import numpy as np
    from petsc4py import PETSc
    from solver_utils import owned_nodal_values, recover_stage_effective_field

    x = A.createVecRight()
    coupling_rhs = None
    H_guess = None
    try:
        if method == "3N":
            m_start.x.petsc_vec.copy(x)
            return x
        coupling_rhs = M.createVecLeft()
        if m_ex is None:
            coupling_rhs.set(0)
        else:
            K.mult(m_ex.x.petsc_vec, coupling_rhs)
            coupling_rhs.scale(A_ex)
        H_guess = recover_stage_effective_field(M, K, mass, m_start.x.petsc_vec, coupling_rhs, vartheta, A_ex)
        if method == "6N":
            first, second = m_start.x.petsc_vec.array_r, H_guess.array_r
        else:
            first = np.zeros(M.getLocalSize()[0], dtype=PETSc.ScalarType)
            second = np.einsum("ij,ij->i", owned_nodal_values(xi), H_guess.array_r.reshape(-1, 3))
        x.setValues(columns[0], first)
        x.setValues(columns[1], second)
        x.assemble()
        return x
    except Exception:
        x.destroy()
        raise
    finally:
        if H_guess is not None:
            H_guess.destroy()
        if coupling_rhs is not None:
            coupling_rhs.destroy()


def gmres_stage(method, solver, V, M, K, mass, m_start, xi, m_ex, vartheta, dt, alpha, A_ex, options):
    from mpi4py import MPI

    columns = None

    def remember_column_maps(blocks):
        nonlocal columns
        A, rows, columns = build_block_matrix(blocks)
        return A, rows, columns

    def solve_with_guess(A, b, _options, _prefix):
        started = MPI.Wtime()
        x = physical_initial_guess(A, method.REALIZATION, columns, M, K, mass, m_start, xi, m_ex, vartheta, A_ex)
        guess_seconds = MPI.Wtime() - started
        try:
            stats = solver.solve(A, b, x, vartheta)
        except Exception:
            x.destroy()
            raise
        stats["initial_guess_seconds"] = guess_seconds
        return x, stats

    with ExitStack() as stack:
        if method.REALIZATION in ("6N", "4N"):
            build_block_matrix = method.block_matrix
            stack.enter_context(patch.object(method, "block_matrix", remember_column_maps))
        stack.enter_context(patch.object(method, "solve_mumps", solve_with_guess))
        return method.solve_stage(V, M, K, mass, m_start, xi, m_ex, vartheta, dt, alpha, A_ex, options)


class GMRESStopped(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__(str(diagnostics))
        self.diagnostics = diagnostics


class UnpreconditionedGMRES:
    def __init__(self):
        self.solvers = {}
        self.iterations = []

    def solve(self, A, b, x, vartheta):
        from mpi4py import MPI
        from petsc4py import PETSc

        started = MPI.Wtime()
        if vartheta not in self.solvers:
            ksp = PETSc.KSP().create(A.comm)
            self.solvers[vartheta] = ksp
            ksp.setType("gmres")
            ksp.setGMRESRestart(OPTIONS["restart"])
            ksp.setInitialGuessNonzero(True)
            ksp.setPCSide(PETSc.PC.Side.RIGHT)
            ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            ksp.setTolerances(rtol=OPTIONS["rtol"], atol=OPTIONS["atol"], max_it=OPTIONS["max_it"])
            ksp.setErrorIfNotConverged(False)
            ksp.getPC().setType("none")
        ksp = self.solvers[vartheta]
        ksp.setOperators(A)
        ksp.setUp()
        setup_seconds = MPI.Wtime() - started

        started = MPI.Wtime()
        ksp.solve(b, x)
        gmres_seconds = MPI.Wtime() - started
        reason = int(ksp.getConvergedReason())
        iterations = int(ksp.getIterationNumber())
        if reason <= 0:
            residual = b.duplicate()
            try:
                A.mult(x, residual)
                residual.aypx(-1., b)
                relative_residual = residual.norm() / max(b.norm(), 1e-30)
            finally:
                residual.destroy()
            step, stage = STAGE_LABELS[len(self.iterations)]
            label = "DIVERGED_ITS" if reason == PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT else str(reason)
            raise GMRESStopped(dict(
                step=step, stage=stage, vartheta=vartheta, ksp_reason=reason, reason=label,
                iterations=iterations, completed_stages=len(self.iterations),
                total_iterations=sum(self.iterations) + iterations, rhs_relative_residual=relative_residual,
                gmres_seconds=gmres_seconds, ksp_setup_seconds=setup_seconds,
            ))
        self.iterations.append(iterations)
        return dict(
            ksp_setup_seconds=setup_seconds, gmres_seconds=gmres_seconds, factor_seconds=0.,
            new_preconditioner=False, krylov_iterations=iterations, ksp_reason=reason,
            ksp_type=ksp.getType(), pc_type=ksp.getPC().getType(), factor_solver="", residual_corrections=0,
            system_dofs=int(A.getSize()[0]), stored_nnz=int(A.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_used"]),
        )

    def solve_tangent(self, A, b, vartheta):
        x = A.createVecRight()
        try:
            x.set(0.)
            return x, self.solve(A, b, x, vartheta)
        except Exception:
            x.destroy()
            raise

    def destroy(self):
        for ksp in self.solvers.values():
            ksp.destroy()
        self.solvers.clear()


class Stopped(RuntimeError):
    pass


class StageILU:
    def __init__(self, options):
        self.options = options
        self.calls = []

    def tangent(self, A, b, vartheta):
        x = A.createVecRight()
        x.set(0)
        try:
            return x, self.solve(A, b, x, vartheta)
        except Exception:
            x.destroy()
            raise

    def solve(self, A, b, x, vartheta):
        from mpi4py import MPI
        from petsc4py import PETSc

        step, stage = STAGE_LABELS[len(self.calls)]
        row = dict(step=step, stage=stage, vartheta=vartheta, system_dofs=A.getSize()[0],
                   setup_seconds=0., gmres_seconds=0., iterations=0, reason=None)
        self.calls.append(row)
        phase = "setup"
        start = MPI.Wtime()
        ksp = PETSc.KSP().create(A.comm)
        try:
            ksp.setOperators(A)
            ksp.setType("gmres")
            ksp.setGMRESRestart(self.options["restart"])
            ksp.setTolerances(**{name: self.options[name] for name in ("rtol", "atol", "max_it")})
            ksp.setInitialGuessNonzero(True)
            ksp.setPCSide(PETSc.PC.Side.RIGHT)
            ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            ksp.setErrorIfNotConverged(False)
            pc = ksp.getPC()
            pc.setType("ilu")
            pc.setFactorSolverType("petsc")
            pc.setFactorLevels(0)
            pc.setFactorOrdering("natural")
            pc.setFactorShift(PETSc.Mat.FactorShiftType.NONE, 0.)
            ksp.setUp()
            row["setup_seconds"] = MPI.Wtime() - start
            phase = "gmres"
            start = MPI.Wtime()
            ksp.solve(b, x)
            row["gmres_seconds"] = MPI.Wtime() - start
            row["iterations"] = ksp.getIterationNumber()
            row["reason"] = ksp.getConvergedReason()
            if row["reason"] <= 0:
                raise Stopped(f"GMRES reason {row['reason']}, {row['iterations']} iterations")
            return dict(krylov_iterations=row["iterations"], ksp_reason=row["reason"],
                        ksp_type=ksp.getType(), pc_type=pc.getType(), factor_solver=pc.getFactorSolverType(),
                        factor_seconds=row["setup_seconds"], gmres_seconds=row["gmres_seconds"],
                        system_dofs=row["system_dofs"], residual_corrections=0,
                        stored_nnz=int(A.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_used"]))
        except PETSc.Error as error:
            row[phase + "_seconds"] = MPI.Wtime() - start
            row["phase"] = phase
            raise Stopped(str(error)) from error
        finally:
            ksp.destroy()


def with_multiplier_diagonal(blocks):
    import numpy as np
    from petsc4py import PETSc
    from solver_utils import block_matrix

    A, rows, columns = block_matrix(blocks)
    try:
        if A.comm.size != 1:
            raise ValueError("The multiplier padding requires serial assembly")
        offsets, indices, values = A.getValuesCSR()
        # The entire lower-right block is empty. Insert a stored zero after each multiplier row.
        n = len(rows[1])
        start = A.getSize()[0]-n
        if (not np.array_equal(rows[1], np.arange(start, start + n))
                or not np.array_equal(columns[1], rows[1])
                or np.max(indices[offsets[start]:]) >= start):
            raise ValueError("Unexpected 4N multiplier block layout")
        locations = offsets[start+1:]
        indices = np.insert(indices, locations, columns[1])
        values = np.insert(values, locations, 0.)
        offsets[start+1:] += np.arange(1,n+1,dtype=offsets.dtype)
        if np.any(values[offsets[start+1:]-1] != 0.):
            raise ValueError("Nonzero multiplier shift")
        padded = PETSc.Mat().createAIJ(size=A.getSize(), csr=(offsets,indices,values), comm=A.comm)
        padded.assemble()
        if padded.getInfo()["nz_used"] != A.getInfo()["nz_used"] + n:
            padded.destroy()
            raise ValueError("Missing diagonal entries in the multiplier block")
        return padded, rows, columns
    finally:
        A.destroy()


def run_case(n, method, backend, repeat, data):
    """Time the solve only, then compare all fields against a fresh direct 6N run."""
    from dolfinx import mesh
    from mpi4py import MPI
    from initial_data import m0
    from prk2_common import solve

    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise ValueError("Use one MPI rank for this benchmark")
    domain = mesh.create_unit_cube(comm, n, n, n, cell_type=mesh.CellType.hexahedron)
    module = importlib.import_module("prk2_" + method)
    solver = None
    kwargs = dict(initial_magnetization=m0, T=T, num_steps=STEPS, alpha=1., A_ex=1.)
    if backend == "direct":
        run = partial(module.solve, magnetic_options=MUMPS)
    else:
        solver = StageILU(GMRES) if backend == "ilu" else UnpreconditionedGMRES()
        kwargs.update(magnetic_options=GMRES if backend == "ilu" else OPTIONS, profile_timings=True)
        if method == "2N":
            tangent = solver.tangent if backend == "ilu" else solver.solve_tangent
            run = partial(module.solve, reference_axis=None, linear_solver=tangent)
        else:
            run = partial(solve, solve_stage=partial(gmres_stage, module, solver),
                          realization=module.REALIZATION)
    row = dict(n=n, method=method, repeat=repeat, solver=backend,
               system_dofs=int(method[0]) * (n + 1)**3)
    stopped = None
    with ExitStack() as stack:
        if backend == "ilu" and method == "4N":
            stack.enter_context(patch.object(module, "block_matrix", with_multiplier_diagonal))
        comm.Barrier()
        start = MPI.Wtime()
        try:
            result = run(domain, **kwargs)
        except GMRESStopped as exc:
            stopped = exc.diagnostics
        finally:
            if backend == "none":
                solver.destroy()
        elapsed = MPI.Wtime() - start
    if stopped is not None:
        return dict(row, status="stopped", elapsed_to_stop_s=elapsed, stop=stopped)
    baseline = data / f"reference_n{n}.npz"
    diff = compare_history(comm, result, n, baseline,
                           save_reference=backend == "direct" and method == "6N" and repeat == 1)
    keep = ("step", "stage", "system_dofs", "ksp_reason", "residual_corrections",
            "krylov_iterations", "gmres_seconds", "factor_seconds")
    stages = [{key: stage[key] for key in keep if key in stage} for stage in result["stage_statistics"]]
    return dict(row, status="completed", solve_seconds=elapsed, stages=stages,
                max_original_residual=result["max_original_residual"],
                max_original_backward_error=result["max_original_backward_error"],
                max_unit_defect=result["max_unit_defect"],
                delta_m=diff["m_accepted"], delta_H=diff["H"], delta_k=diff["k"],
                energy=result["energy_history"])


def prepare(cpu=None):
    """Bind one worker and check the solver's MPI rank and thread budget."""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if cpu is None:
        cpu = min(os.sched_getaffinity(0))
    if cpu not in os.sched_getaffinity(0):
        raise RuntimeError(f"Requested CPU {cpu} is outside the worker affinity mask")
    os.sched_setaffinity(0, {cpu})
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1 or os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("Use a single MPI rank bound to one logical CPU")


def schedule(quick):
    """Yield one worker per A/C2 case and one per published ILU batch."""
    grids = (4,) if quick else GRIDS
    orders = RUN_ORDERS[:1] if quick else RUN_ORDERS
    yield "A-warmup", [(4, "6N", "direct", 1)]
    for n in grids:
        for repeat, methods in enumerate(orders, 1):
            for method in methods:
                yield "A", [(n, method, "direct", repeat)]

    # The small C2 check needs its own direct reference, separate from measured runs.
    yield "C2-warmup", [(4, "6N", "direct", 1)]
    for method in METHODS:
        yield "C2-warmup", [(4, method, "none", 1)]
    n = grids[-1]
    for repeat, methods in enumerate(orders, 1):
        for method in methods:
            yield "C2", [(n, method, "none", repeat)]

    # Retain the order within each ILU batch, omitting exploratory configurations.
    standard = ("6N", "3N", "2N")
    yield "ILU-1", [(n, method, "ilu", 1) for method in standard]
    if not quick:
        yield "ILU-2", ([(n, method, "ilu", 2) for method in standard] +
                        [(n, method, "ilu", 3) for method in reversed(standard)])
    yield "ILU-4N", [(n, "4N", "ilu", r) for r in range(1, len(orders) + 1)]


def worker(cpu, data, cases, result_file):
    prepare(cpu)
    if cases[0][2] == "ilu":
        from dolfinx import mesh
        from mpi4py import MPI
        from solver_utils import setup_q1_gll_discretization, destroy
        domain = mesh.create_unit_cube(MPI.COMM_WORLD, 4, 4, 4, cell_type=mesh.CellType.hexahedron)
        _, mass_matrix, stiffness, mass, _ = setup_q1_gll_discretization(domain)
        destroy([mass_matrix, stiffness, mass])
    rows = []
    for n, method, backend, repeat in cases:
        print(f"Starting {backend} n={n} {method} repeat {repeat}", flush=True)
        row = run_case(n, method, backend, repeat, data)
        rows.append(row)
        print(row["status"], row.get("solve_seconds", row.get("stop")), flush=True)
    result_file.write_text(json.dumps(dict(pid=os.getpid(), cpu=cpu, rows=rows),
                                      allow_nan=False), encoding="utf-8")


def records_digest(rows):
    encoded = json.dumps(rows, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reference_digest(data, row):
    import numpy as np
    from zipfile import BadZipFile

    n = row["n"]
    path = data / f"reference_n{n}.npz"
    try:
        with np.load(path, allow_pickle=False) as saved:
            fields = saved["fields"]
            if (fields.shape != ((n + 1)**3, len(STAGE_LABELS)*9 + STEPS*3)
                    or fields.dtype != np.float64 or not np.isfinite(fields).all()
                    or not np.array_equal(saved["energy"], row["energy"])):
                raise ValueError(f"Invalid reference fields on grid {n}")
    except (OSError, BadZipFile, KeyError, TypeError, EOFError) as exc:
        raise ValueError(f"Cannot read {path.name}") from exc
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_worker(data, entry, group, cases, cpu, records, offset):
    """A worker is the smallest unit that can be reused, including an entire ILU batch."""
    warmup = group.endswith("-warmup")
    if (entry["group"] != group or entry["warmup"] is not warmup
            or list(map(tuple, entry["cases"])) != cases or entry["cpu"] != cpu
            or type(entry["pid"]) is not int or entry["pid"] <= 0):
        raise ValueError(f"Invalid {group} schedule, worker or CPU")
    if warmup:
        return offset
    rows = records[offset:offset + len(cases)]
    keys = [(r["n"], r["method"], r["solver"], r["repeat"]) for r in rows]
    if keys != cases or records_digest(rows) != entry["records_sha256"]:
        raise ValueError(f"Invalid or incomplete {group} measurements")
    if cases[0][1:] == ("6N", "direct", 1):
        if reference_digest(data, rows[0]) != entry["reference_sha256"]:
            raise ValueError(f"Changed reference on grid {cases[0][0]}")
    return offset + len(rows)


def resume_prefix(data, cpu, validate):
    import shutil
    import tempfile

    backup = Path(tempfile.mkdtemp(prefix="before-resume-", dir=data))
    for name in ("records.json", "launches.json"):
        if (data / name).is_file():
            shutil.copy2(data / name, backup / name)
    reusable = {}
    keep = set()
    try:
        records = json.loads((backup / "records.json").read_text(encoding="utf-8"))
        launches = json.loads((backup / "launches.json").read_text(encoding="utf-8"))
        offset = 0
        for index, ((group, cases), entry) in enumerate(zip(schedule(False), launches), 1):
            end = verify_worker(data, entry, group, cases, cpu, records, offset)
            if not entry["warmup"]:
                rows = records[offset:end]
                validate(rows)
                reusable[index] = entry, rows
                if cases[0][1:] == ("6N", "direct", 1):
                    keep.add(cases[0][0])
            offset = end
    except (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError) as exc:
        print(f"End of usable checkpoint: {exc}", flush=True)
    for n in set(GRIDS) - keep:
        path = data / f"reference_n{n}.npz"
        if path.is_file():
            shutil.copy2(path, backup / path.name)
    print(f"Reusing {len(reusable)} measured workers. Prior records in {backup.name}", flush=True)
    return reusable


def save_checkpoint(data, records, launches):
    # Write the launch log last. An uncommitted tail is rerun after interruption.
    for name, value in (("records", records), ("launches", launches)):
        pending = data / (name + ".tmp")
        pending.write_text(json.dumps(value, allow_nan=False, indent=1) + "\n", encoding="utf-8")
        pending.replace(data / (name + ".json"))


def compute(data, quick=False, *, resume=False, validate):
    """Run sequentially. Process startup, checks and I/O are outside solve_seconds."""
    import shutil
    import subprocess
    import tempfile

    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use Linux or WSL2 with MPICH for the magnetic benchmark.")
    cpu = min(os.sched_getaffinity(0))
    mpi = shutil.which("mpiexec")
    if mpi is None:
        raise RuntimeError("This benchmark requires MPICH mpiexec.")
    launcher = [mpi, "-bind-to", f"user:{cpu}", "-n", "1"]
    python = [sys.executable, "-B", "-u", str(Path(__file__).resolve())]
    records, launches = [], []
    reusable = resume_prefix(data, cpu, validate) if resume else {}
    with tempfile.TemporaryDirectory(prefix="warmup-", dir=data) as temp:
        scratch = Path(temp)
        for index, (group, cases) in enumerate(schedule(quick), 1):
            if index in reusable:
                entry, rows = reusable[index]
                launches.append(entry)
                records.extend(rows)
                print(f"Worker {index}: reusing {group} measurements", flush=True)
                continue
            warmup = group.endswith("-warmup")
            folder = scratch / group if warmup else data
            folder.mkdir(exist_ok=True)
            result_file = scratch / f"worker-{index}.json"
            print(f"Worker {index}: {group}, CPU {cpu}", flush=True)
            prefix = launcher if not group.startswith("ILU-") else []
            subprocess.run([*prefix, *python, str(cpu), str(folder), json.dumps(cases),
                            str(result_file)], check=True)
            result = json.loads(result_file.read_text(encoding="utf-8"))
            rows = result.pop("rows")
            keys = [(r["n"], r["method"], r["solver"], r["repeat"]) for r in rows]
            if keys != cases or result["cpu"] != cpu:
                raise ValueError(f"Worker {index} returned the wrong cases or CPU")
            entry = dict(group=group, warmup=warmup, cases=cases, **result)
            if warmup:
                if any(r["status"] != "completed" for r in rows):
                    raise ValueError(f"Incomplete {group} on the small grid")
            else:
                validate(rows)
                entry["records_sha256"] = records_digest(rows)
                if cases[0][1:] == ("6N", "direct", 1):
                    entry["reference_sha256"] = reference_digest(data, rows[0])
                records.extend(rows)
            launches.append(entry)
            if not warmup:
                save_checkpoint(data, records, launches)
        save_checkpoint(data, records, launches)


if __name__ == "__main__":
    worker(int(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]), Path(sys.argv[4]))
