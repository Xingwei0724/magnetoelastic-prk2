"""Command line interface for the magnetoelasticity experiments. See README.md."""
import argparse
import datetime as dt
import hashlib
import json
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import tempfile
import shlex

ROOT = Path(__file__).resolve().parent
FOLDERS = sorted(p for p in (ROOT / "experiments").glob("[0-9][0-9]_*") if p.is_dir())
EXPERIMENTS = {p.name[:2]: p for p in FOLDERS}
REFERENCES = ROOT / "reference_data"
RUNS = ROOT / "results"
PRODUCTS = {
    "01": ["table_2.csv", "table_3.csv"],
    "02": ["table_4.csv", "table_5.csv"],
    "03": ["prk2_bdf2_exchange.eps", "prk2_energy_boundedness.pdf"],
    "04": ["hu_q2_comparison.eps", "hu_q2_work_precision.eps"],
    "05": ["table_6.csv", "bar_initial_magnetostriction_3d.pdf", "bar_direct_response.eps",
           "bar_direct_midplane.pdf", "bar_inverse_response.eps", "bar_inverse_3d.pdf"],
    "06": ["stoney_bilayer.pdf", "bilayer_magnetization_bending.pdf", "bilayer_rate_response.pdf"],
}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def integrity(ids):
    manifest = json.loads((ROOT / "reference_sha256.json").read_text("utf-8"))
    for key in ids:
        expected = {k: v for k, v in manifest.items() if k.startswith(key + "/")}
        if not expected:
            raise ValueError("Missing reference inventory for " + key)
        files = {p.relative_to(REFERENCES).as_posix() for p in (REFERENCES / key).rglob("*")
                 if p.is_file() and not p.name.startswith(".") and p.name != "Thumbs.db"}
        if files != set(expected):
            raise ValueError("Unexpected or missing reference files: " + str(files ^ set(expected)))
        for name, expected_hash in expected.items():
            if digest(REFERENCES / name) != expected_hash:
                raise ValueError("Modified reference file: " + name)
    print("Reference checksums passed for", ", ".join(ids), flush=True)


def check_inventory():
    if len(FOLDERS) != len(EXPERIMENTS) or set(EXPERIMENTS) != set(PRODUCTS):
        raise RuntimeError("Expected one experiment directory for each of 01 through 06.")
    for folder in EXPERIMENTS.values():
        if not (folder / "driver.py").is_file():
            raise RuntimeError("Missing driver in " + folder.name)


def toolchain():
    """Test compilation and both MPICH binding modes."""
    import sysconfig
    from mpi4py import MPI
    if MPI.get_vendor()[0] != "MPICH":
        raise RuntimeError("The paper profiles use MPICH.")
    compiler = shlex.split(os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc")
    with tempfile.TemporaryDirectory() as tmp:
        target = str(Path(tmp) / "cc-probe")
        subprocess.run([*compiler, "-x", "c", "-", "-o", target],
                       input=b"int main(void){return 0;}\n", check=True, timeout=60)
        subprocess.run([target], check=True, timeout=30)
    cpu = min(os.sched_getaffinity(0))
    for binding, ranks in ((f"user:{cpu}", 1), ("core", 2)):
        script = ("import os; from mpi4py import MPI; c = MPI.COMM_WORLD; "
                  "masks = c.allgather(sorted(os.sched_getaffinity(0))); "
                  f"ok = len(masks) == {ranks} and " +
                  (f"masks[0] == [{cpu}]" if ranks == 1 else "set(masks[0]).isdisjoint(masks[1])") +
                  "; print('Affinity:', masks) if c.rank == 0 else None; raise SystemExit(int(not ok))")
        subprocess.run(["mpiexec", "-n", str(ranks), "-bind-to", binding,
                        sys.executable, "-B", "-c", script], check=True, timeout=90)
    print("Compiler and MPI checks passed:", compiler[0], MPI.get_vendor())


def check(light):
    import numpy
    import scipy
    import matplotlib
    for mod in [numpy, scipy, matplotlib]:
        print(mod.__name__, mod.__version__)
    if not light:
        if sys.platform != "linux":
            raise RuntimeError("Use Linux or WSL2 for the finite element environment.")
        import basix
        import dolfinx
        import mpi4py
        import petsc4py
        import ufl
        from petsc4py import PETSc
        for mod in [dolfinx, basix, mpi4py, petsc4py, ufl]:
            print(mod.__name__, mod.__version__)
        print("PETSc", PETSc.Sys.getVersion(), PETSc.ScalarType, "mpiexec", shutil.which("mpiexec"))
        if (not shutil.which("mpiexec") or PETSc.ScalarType != numpy.float64 or
                not PETSc.Sys.hasExternalPackage("mumps")):
            raise RuntimeError("Full runs need mpiexec and double real PETSc with MUMPS.")
        if not dolfinx.__version__.startswith("0.10."):
            raise RuntimeError("This release targets DOLFINx 0.10.x.")
        toolchain()
    print("Environment check passed.")


def run_one(key, args, stamp):
    action = args.action
    folder = EXPERIMENTS[key]
    base = RUNS / stamp / key
    output = base / "output"
    output.mkdir(parents=True, exist_ok=False)
    if action in ("quick", "full"):
        data = base / "data"
        data.mkdir()
    elif args.reference or (action == "plot" and not args.run_id):
        data = REFERENCES / key
    else:
        if args.run_id:
            source = RUNS / args.run_id / key
        else:
            candidates = sorted({p.parent for p in RUNS.glob("full-*/" + key + "/state.json")} |
                                {p.parent / key for p in RUNS.glob("full-*/plan.json")
                                 if key in json.loads(p.read_text("utf-8"))["experiments"]})
            if not candidates:
                raise ValueError("No full run for " + key + ". Use verify --reference for archive checks.")
            source = candidates[-1]
            if not (source / "state.json").is_file():
                raise ValueError("The latest full run did not reach " + key + ". Use --run-id explicitly.")
        info = json.loads((source / "state.json").read_text("utf-8"))
        if info["action"] != "full" or info["status"] != "pass" or info["experiment"] != key:
            raise ValueError("Expected a completed full run for " + key + ". See " + str(source))
        data = source / "data"
        if not data.is_dir():
            raise FileNotFoundError(data)
    env = os.environ.copy()
    for name in ("REPRO_RESUME", "REPRO_PREVIOUS"):
        env.pop(name, None)
    env.update(PYTHONPATH=os.pathsep.join(str(ROOT / x) for x in (
        "src", "src/elements", "src/solvers/cuboid", "src/solvers/magnetic")),
        PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="0", PYTHONUNBUFFERED="1", PYTHONUTF8="1",
        MPLBACKEND="Agg", XDG_CACHE_HOME=str(RUNS / ".cache"), MPLCONFIGDIR=str(base / ".mpl"),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
        REPRO_WORKERS=str(args.workers))
    if action in ("quick", "full"):
        # Concurrent bilayer jobs can share a cold FFCx cache. Let compilation finish.
        jit_options = {"timeout": 1200}
        if key == "01" and action == "quick":
            # Avoid long compiler optimization of the tetrahedral smoke test.
            jit_options["cffi_extra_compile_args"] = ["-O0", "-g0"]
        dump(base / "dolfinx_jit_options.json", jit_options)
    cmd = [sys.executable, "-B", str(folder / "driver.py"), action, str(data), str(output)]
    state = dict(status="running", action=action, experiment=key,
                 source=data.relative_to(ROOT).as_posix(), python=sys.version,
                 platform=platform.platform(), workers=args.workers,
                 command=sys.argv[1:], started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 code_sha256={p.relative_to(ROOT).as_posix(): digest(p)
                              for p in [ROOT / "run.py", *sorted((ROOT / "src").rglob("*.py")),
                                        *sorted(folder.rglob("*.py"))]})
    state["packages"] = {}
    for package in ("numpy", "matplotlib", "scipy", "fenics-dolfinx", "fenics-basix",
                    "fenics-ufl", "mpi4py", "petsc4py"):
        try:
            state["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    state["settings"] = {x: env[x] for x in ("REPRO_BAR_RANKS", "REPRO_ENERGY_RANKS",
                          "REPRO_WORKERS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
                          if x in env}
    state["reference_manifest_sha256"] = digest(ROOT / "reference_sha256.json")
    if action == "full":
        state["machine"] = dict(host=platform.node(), cores=os.cpu_count(),
                                cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [])
    if args.resume:
        state["resumed_from"] = args.resume
    dump(base / "state.json", state)
    print(f"[{key}] {action}  input={state['source']}  log={base / 'run.log'}", flush=True)
    start = time.monotonic()
    try:
        if args.resume:
            previous = RUNS / args.resume / key
            if (previous / "state.json").exists():
                old = json.loads((previous / "state.json").read_text("utf-8"))
                for attr in ("action", "experiment", "code_sha256", "reference_manifest_sha256",
                             "python", "packages", "platform", "machine", "settings"):
                    if state[attr] != old.get(attr):
                        raise ValueError(f"Cannot resume {key}: {attr} changed. Start a fresh run.")
                source = previous / "data"
                if not source.is_dir() or source.is_symlink() or any(f.is_symlink() for f in source.rglob("*")):
                    raise ValueError("Expected a regular data directory for " + key)
                env["REPRO_RESUME"] = "1"
                if key in ("02", "04"):
                    shutil.copytree(source, data, dirs_exist_ok=True)
                else:
                    env["REPRO_PREVIOUS"] = str(source)
        with (base / "run.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print((base / "run.log").read_text("utf-8", errors="replace")[-2000:], file=sys.stderr)
            raise RuntimeError(f"{folder.name} exited with {result.returncode}")
        if action in ("verify", "quick"):
            report = json.loads((output / "verification.json").read_text("utf-8"))
            if report["status"] != "pass":
                raise ValueError("Failed check. See " + str(output))
        if action == "plot":
            for name in PRODUCTS[key]:
                if not (output / name).is_file() or (output / name).stat().st_size == 0:
                    raise ValueError("Missing product: " + name)
        if action == "full" and not any(p.is_file() for p in data.rglob("*")):
            raise ValueError("No computed data.")
        state["status"] = "pass"
    except BaseException as exc:
        state.update(status="fail", error=str(exc))
        if action in ("verify", "quick") and not (output / "verification.json").exists():
            dump(output / "verification.json", dict(status="fail", error=str(exc)))
        raise
    finally:
        state["seconds"] = round(time.monotonic() - start, 3)
        dump(base / "state.json", state)
        print(f"[{key}] {state['status']}  {state['seconds']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "plot", "quick", "full", "verify"))
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--experiment", choices=tuple(EXPERIMENTS))
    target.add_argument("--all", action="store_true", help="Run the six experiments in paper order.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--reference", action="store_true", help="Check the archived data only.")
    src.add_argument("--run-id", help="Plot or verify a specific completed full run.")
    src.add_argument("--resume", metavar="FULL_RUN_ID",
                     help="Reuse completed work in a new full run. The previous run stays intact.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent bilayer cases (full only).")
    parser.add_argument("--plot-only", action="store_true", help="Check the lightweight environment.")
    args = parser.parse_args()
    if args.workers < 1 or (args.workers != 1 and args.action != "full"):
        parser.error("--workers requires full and a positive number")
    if args.plot_only and args.action != "check":
        parser.error("--plot-only is for check")
    if (args.reference or args.run_id) and args.action not in ("verify", "plot"):
        parser.error("choose a data source only for plot or verify")
    if args.resume and args.action != "full":
        parser.error("--resume requires full")
    source_id = args.run_id or args.resume
    if source_id is not None and (not source_id.startswith("full-") or Path(source_id).name != source_id):
        parser.error("Expected a full run ID under results")
    if args.all or args.action == "check":
        check_inventory()
    if len(FOLDERS) != len(EXPERIMENTS):
        parser.error("Duplicate experiment numbers")
    if args.action != "check" and not (args.all or args.experiment):
        parser.error("select --all or --experiment NN")
    ids = [args.experiment] if args.experiment else list(EXPERIMENTS)
    if args.resume:
        if sys.platform != "linux":
            parser.error("Use Linux or WSL2 for full runs")
        previous = RUNS / args.resume
        plan = previous / "plan.json"
        if not plan.is_file() or previous.resolve().parent != RUNS.resolve():
            parser.error("No resumable full run with that ID in this release")
        original = json.loads(plan.read_text("utf-8"))
        if original.get("action") != "full" or not set(ids).issubset(original["experiments"]):
            parser.error("Select only experiments requested in the previous full run")
        import fcntl
        source_lock = plan.open("rb")
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    if sys.version_info < (3,11):
        parser.error("Python 3.11 or newer is required.")
    integrity(ids)
    if args.action == "check":
        print("Python", sys.version.split()[0])
        check(args.plot_only)
        return
    stamp = args.action + "-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.action == "full":
        if not sys.platform.startswith("linux"):
            parser.error("Use Linux or WSL2 for full runs")
        import fcntl
        path = RUNS / stamp / "plan.json"
        dump(path, dict(action=args.action, experiments=ids, resumed_from=args.resume))
        run_lock = path.open("r+b")
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("Run ID:", stamp, flush=True)
    failures = {}
    for key in ids:
        try:
            run_one(key, args, stamp)
        except Exception as exc:
            failures[key] = str(exc)
            print(f"[{key}] FAILED: {exc}", file=sys.stderr, flush=True)
    dump(RUNS / stamp / "summary.json", dict(experiments=ids, failures=failures,
                                          status="fail" if failures else "pass"))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
