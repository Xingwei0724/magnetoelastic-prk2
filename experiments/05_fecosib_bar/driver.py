"""Run the clamped-bar experiments or reconstruct Figures 5--9 and Table 6."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "reference_data"


def make_table(output):
    import parameters as p
    rows = [
        ("vacuum permeability", p.MU0, "N/A^2", "S0", p.S0/1e6, "MPa"),
        ("saturation magnetization", p.MS, "A/m", "exchange length", p.ELL*1e9, "nm"),
        ("exchange stiffness", p.A, "J/m", "time scale", 1e12/p.TIME_SCALE, "ps"),
        ("gyromagnetic ratio", p.GAMMA, "rad/(s T)", "A_ex", 1., "1"),
        ("Gilbert damping", p.ALPHA, "1", "rho", p.ETA, "1"),
        ("mass density", p.DENSITY, "kg/m^3", "mu", p.MU, "1"),
        ("shear modulus", p.MU_PA/1e9, "GPa", "lambda", p.LAM, "1"),
        ("first Lame parameter", p.LAM_PA/1e9, "GPa", "kappa", p.KAPPA, "1"),
        ("saturation magnetostriction", p.LAMBDA_S, "1", "", "", "")
    ]
    with (output/"table_6.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("input", "value", "unit", "derived", "derived_value", "derived_unit"))
        writer.writerows(rows)


def render(data, output):
    import matplotlib
    matplotlib.use("Agg")
    from plot import plot
    import plot_initial_3d, plot_direct_midplane, plot_inverse_3d
    for func, source in ((plot_initial_3d.plot, "inverse_fields"),
                         (plot_direct_midplane.plot, "direct_fields"),
                         (plot_inverse_3d.plot, "inverse_fields"),
                         (plot, ".")):
        with matplotlib.rc_context():
            func(data/source, output)
    make_table(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("full", "quick", "verify", "plot"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    quick = args.action == "quick"
    if output.is_relative_to(REFERENCE):
        raise ValueError("Reference data are read-only")
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "plot":
        render(data, output)
        return
    if args.action == "full" or quick:
        if data.is_relative_to(REFERENCE) or (data.exists() and any(data.iterdir())):
            raise ValueError("Choose an empty directory outside reference_data")
        ranks = int(os.getenv("REPRO_BAR_RANKS", "1" if quick else "8"))
        if ranks < 1:
            raise ValueError("REPRO_BAR_RANKS must be positive")
        data.mkdir(parents=True, exist_ok=True)
        for experiment in ("direct", "inverse_transverse"):
            cmd = ["mpiexec", "-n", str(ranks), sys.executable, "-B", str(HERE/"solve.py"),
                   experiment, str(data)]
            if quick:
                subprocess.run(cmd + ["--quick"], check=True)
            else:
                from run_checkpoint import run_unit
                fields = "direct_fields" if experiment == "direct" else "inverse_fields"
                def calculate():
                    subprocess.run(cmd, check=True)
                run_unit(data, experiment, [experiment + ".txt", fields], calculate)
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
