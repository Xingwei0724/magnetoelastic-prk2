"""Section 6.3. Regenerate Figures 1 and 2 or rerun the energy experiments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "reference_data"
PROGRAMS = ("prk2_bdf2_comparison.py", "energy_boundedness.py", "lambda_consistency.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plot", "full", "quick", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    quick = args.action == "quick"
    if output.is_relative_to(REFERENCE):
        raise ValueError("Reference data are read-only")
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "plot":
        from plot_energy import plot_comparison, plot_boundedness
        plot_comparison(data, output)
        plot_boundedness(data, output)
        return
    if args.action == "full" or quick:
        if data.is_relative_to(REFERENCE) or (data.exists() and any(data.iterdir())):
            raise ValueError("Choose an empty directory outside reference_data")
        ranks = int(os.getenv("REPRO_ENERGY_RANKS", "1" if quick else "2"))
        if ranks < 1:
            raise ValueError("REPRO_ENERGY_RANKS must be positive")
        data.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, REPRO_ENERGY_DATA=str(data), REPRO_ENERGY_MODE=args.action)
        env.setdefault("XDG_CACHE_HOME", str(output/".cache"))
        for program in PROGRAMS:
            cmd = ["mpiexec", "-n", str(ranks), sys.executable, "-B", str(HERE/program)]
            def calculate():
                subprocess.run(cmd, check=True, env=env)
            if quick:
                calculate()
            else:
                from run_checkpoint import run_unit
                name = "prk2_bdf2_exchange" if program == PROGRAMS[0] else Path(program).stem
                run_unit(data, name, [name], calculate)
    if args.action == "verify" or quick:
        from verification import verify
        report = output/"verification.json"
        try:
            summary = verify(data, quick=quick)
        except Exception as exc:
            report.write_text(json.dumps({"status": "fail", "error": str(exc)}, indent=2), encoding="utf-8")
            raise
        summary["status"] = "pass"
        report.write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
