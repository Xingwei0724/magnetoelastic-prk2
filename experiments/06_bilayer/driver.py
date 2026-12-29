"""Run the film-substrate experiment from any working directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[1] / "reference_data"
sys.dont_write_bytecode = True


def quick(data):
    import numpy as np
    from direct import Bilayer, equilibrate, compare, write
    from held_field import trajectory
    import loading_rate

    b = Bilayer(4, 3, 1, .1)
    try:
        m0, s0, u0, it, torque = equilibrate(b, 0.)
        (m, s, u), history, diag = trajectory(b, 80., 1., 4)
        row = compare(b, m, s, u, b.observation(b.film_stress(s0), u0))
        write(data / "held_history.txt", history)
        write(data / "endpoint.txt", [{**row, **diag}])
        loading_rate.HOLD = 2
        loading_rate.solve(b, (m0, s0, u0), 3, 1, data)
        fixed = np.genfromtxt(data / "fixed_m_3_dt1.txt", names=True, delimiter="\t")
        np.testing.assert_array_equal(fixed["t_ps"], [3, 4, 5])
        if not np.isfinite(fixed["static_dkx_per_m"]).all():
            raise ArithmeticError("Non-finite static curvature")
        return dict(mesh=[4, 4, 4], equilibrium_iterations=it, torque=float(torque),
                    held_cn_gap=float(diag["max_cn_gap"]), unit_error=float(row["unit_error"]),
                    max_static_residual=float(b.residual), transient_steps=5)
    finally:
        b.close()


def full():
    workers = int(os.environ.get("REPRO_WORKERS", "1"))
    if workers < 1:
        raise ValueError("REPRO_WORKERS must be positive")
    for script, args in (("refined.py", ["all", str(workers)]), ("refined_post.py", [])):
        subprocess.run([sys.executable, "-B", "-u", str(HERE / script), *args], check=True)


def plot(data, output):
    from plot import plot_constant, plt
    from plot_loading_rate import plot_rates
    with plt.rc_context():
        plot_constant(data / "thin_field", output)
    with plt.rc_context():
        plot_rates(data / "fixed_m", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plot", "quick", "full", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    if output.is_relative_to(REFERENCES):
        parser.error("Output cannot be written into reference_data")
    if args.action in {"quick", "full"}:
        if data.is_relative_to(REFERENCES) or (data.exists() and any(data.iterdir())):
            parser.error("Select a new, empty data directory outside reference_data")
        data.mkdir(parents=True, exist_ok=True)
        os.environ["BILAYER_RESULTS"] = str(data)
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "plot":
        plot(data, output)
    elif args.action == "full":
        full()
    else:
        report = output / "verification.json"
        try:
            if args.action == "quick":
                results = quick(data)
            else:
                from verification import verify
                results = verify(data, REFERENCES / "06")
            record = dict(status="pass", action=args.action, **results)
            report.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except Exception as exc:
            report.write_text(json.dumps(dict(status="fail", action=args.action, error=str(exc)),
                                         indent=2) + "\n", encoding="utf-8")
            raise
        print(f"{args.action} passed: {report}")


if __name__ == "__main__":
    main()
