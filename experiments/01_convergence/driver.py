"""Build Tables 2 and 3 from final-time solution differences."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from parameters import SPACE_LEVELS, TIME_LEVELS, RANKS

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "reference_data/01"
FAMILIES = ("cuboid", "tetrahedron")
STUDIES = {"space": SPACE_LEVELS, "time": TIME_LEVELS}
FIELDS = ("m_L2", "m_H1", "sigma_L2", "u_L2")
RTOL = 6e-4


def run_studies(data, mode):
    data.mkdir(parents=True, exist_ok=True)
    if any(data.iterdir()):
        raise ValueError("Choose a fresh directory for the convergence results")
    for study in STUDIES:
        for family in FAMILIES:
            key = f"{family}_{study}"
            command = [sys.executable, "-B", str(HERE / "solve.py"), family, study,
                       mode, str(data / f"{key}.csv")]
            if mode == "full":
                launcher = Path(sys.executable).with_name("mpiexec")
                exe = str(launcher) if launcher.is_file() else shutil.which("mpiexec")
                if not exe:
                    raise RuntimeError("mpiexec is required for the paper profiles")
                command = [exe, "-n", str(RANKS[key]), *command]
            print(f"Starting {key} ({mode})", flush=True)
            def calculate():
                subprocess.run(command, check=True)
            if mode == "full":
                from run_checkpoint import run_unit
                run_unit(data, key, [key + ".csv"], calculate)
            else:
                calculate()


def read_errors(filename, levels):
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [(int(r["coarse"]), int(r["fine"])) for r in rows] != list(zip(levels, levels[1:])):
        raise ValueError(f"Missing or unexpected levels in {filename.name}")
    errors = [{k: float(r[k]) for k in FIELDS} for r in rows]
    for k in FIELDS:
        if any(not (0 < r[k] < math.inf) for r in errors):
            raise ValueError(f"Nonpositive or nonfinite {k} in {filename.name}")
        if any(a[k] <= b[k] for a, b in zip(errors, errors[1:])):
            raise ValueError(f"{k} does not decrease in {filename.name}")
    return errors


def report(data, output, quick, tables):
    counts = {}
    max_relative = 0.
    for table_no, (study, paper_levels) in enumerate(STUDIES.items(), 2):
        levels = [2, 4] if quick else paper_levels
        rows = []
        for family in FAMILIES:
            filename = f"{family}_{study}.csv"
            errors = read_errors(data / filename, levels)
            counts[filename] = len(errors) * len(FIELDS)
            if not quick:
                ref = read_errors(REFERENCE / filename, levels)
                for n, actual, expected in zip(levels, errors, ref):
                    for k in FIELDS:
                        gap = abs(actual[k] - expected[k]) / expected[k]
                        max_relative = max(max_relative, gap)
                        if gap > RTOL:
                            raise ValueError(f"{filename} level {n}, {k} relative error {gap:g} > {RTOL}")
            for i, error in enumerate(errors):
                row = [family, f"1/{levels[i]}" if study == "space" else levels[i]]
                for k in FIELDS:
                    rate = math.log2(errors[i-1][k] / error[k]) if i else None
                    row.extend([f"{error[k]:.3e}", f"{rate:.2f}" if i else ""])
                rows.append(row)
        if tables:
            with (output / f"table_{table_no}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["mesh", "h" if study == "space" else "N_t",
                                 *(name for k in FIELDS for name in (k, k + "_Rate"))])
                writer.writerows(rows)
    return dict(status="pass", source="archive" if data == REFERENCE else "computed",
                profile="quick" if quick else "paper", values_checked=counts,
                rtol=None if quick else RTOL, max_relative_error=None if quick else max_relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("quick", "full", "plot", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    if output.is_relative_to(REFERENCE.parent):
        raise ValueError("Reference data are read-only")
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.action in ("quick", "full"):
            if data.is_relative_to(REFERENCE.parent):
                raise ValueError("Reference data are read-only")
            run_studies(data, args.action)
        info = report(data, output, args.action == "quick", args.action != "verify")
        if args.action != "plot":
            (output / "verification.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"Section 6.1 {args.action} passed for {sum(info['values_checked'].values())} errors")
    except Exception as exc:
        if args.action != "plot":
            (output / "verification.json").write_text(json.dumps(dict(status="fail", error=str(exc)),
                                                                  indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
