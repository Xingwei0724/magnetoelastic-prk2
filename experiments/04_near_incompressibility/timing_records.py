"""Validation and restart of per-configuration timing files."""
from contextlib import contextmanager
import csv
import io
import json
import math
import os
from pathlib import Path
import tempfile


@contextmanager
def atomic_output(path):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".",
                                     suffix=".tmp", delete=False, newline="", encoding="utf-8") as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def validate_trial(r, n, lam):
    if None in r or any(value is None for value in r.values()):
        raise ValueError("Incomplete timing row")
    steps = int(r["steps"])
    expected = {"mesh_n": n, "cells": n**3, "matrix_assemblies": 1, "cn_calls": steps}
    for stage, solves in (("initial", 1), ("cn", steps)):
        for k in ("matrix", "symbolic", "numeric"):
            expected[f"{stage}_{k}_count"] = 1
        for k in ("backsolve", "ksp"):
            expected[f"{stage}_{k}_count"] = solves
    for name, value in expected.items():
        if int(r[name]) != value:
            raise ValueError(f"{name} must be {value}, got {r[name]}")
    if (r["variant"] not in ("hu", "q2_zero_lift") or float(r["lambda"]) != lam
            or steps not in ((2,) if n == 2 else (5, 10, 20, 40))
            or not 1 <= int(r["repeat"]) <= (1 if n == 2 else 3)
            or float(r["dt"]) != 0.02/steps or int(r["elastic_dofs"]) <= 0
            or (r["ksp_type"], r["pc_type"], r["factor_solver"]) != ("preonly", "lu", "mumps")):
        raise ValueError("Timing row does not match the requested case")
    if not 0 <= float(r["unit_error"]) < 1e-12:
        raise ValueError("Invalid nodal unit-length defect")
    for name in ("m_L2", "total_s", "setup_s", "advance_s", "cn_mechanical_s"):
        if not 0 < float(r[name]) < math.inf:
            raise ValueError(f"Invalid {name}")
    if float(r["cn_mechanical_s"]) > float(r["advance_s"]):
        raise ValueError("CN mechanics exceeds the time-stepping interval")


def read_checkpoint(folder, metadata):
    saved = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if saved != json.loads(json.dumps(metadata)):
        raise ValueError("Run settings, environment or source files changed since the first batch")
    path = folder / "timings.csv"
    if not path.exists():
        return []
    content = path.read_bytes()
    complete = content[:content.rfind(b"\n") + 1]
    reader = csv.DictReader(io.StringIO(complete.decode("utf-8-sig")), strict=True)
    records = []
    seen = set()
    for row in reader:
        validate_trial(row, metadata["mesh_n"], metadata["lambda"])
        for key in ("repeat", "steps", "mesh_n", "cells", "elastic_dofs"):
            row[key] = int(row[key])
        for key in ("lambda", "dt", "m_L2", "total_s", "setup_s", "advance_s"):
            row[key] = float(row[key])
        key = row["variant"], row["steps"], row["repeat"]
        if key in seen:
            raise ValueError(f"Duplicate saved timing for {key}")
        seen.add(key)
        records.append(row)
    if content != complete:
        # An uncommitted last line can end in a valid-looking but truncated number.
        with tempfile.NamedTemporaryFile(dir=folder, prefix="timings.csv.", suffix=".bak",
                                         delete=False) as backup:
            backup.write(content)
        print(f"Unterminated last row in {path}. Preserved the original in {backup.name}.", flush=True)
    return records


def save_rows(path, records):
    with atomic_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
