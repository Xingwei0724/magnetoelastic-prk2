"""Generate the paper's combined Hu/Q2 work–precision figure."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter


RUN = Path(__file__).resolve().parent
DATA = RUN.parents[1] / "reference_data/04/work_precision"
OUTPUT = Path.cwd() / "results/figures"
STEPS = (5, 10, 20, 40)
MESHES = (8, 16)
LAMBDAS = (1, 10)
METHODS = (
    ("hu", r"Hu $k=2$", "#006d9c", "o"),
    ("q2_zero_lift", r"Continuous $Q_2$", "#af4933", "s"),
)


def load_case(data_dir, mesh, lam):
    path = data_dir / f"n{mesh}" / f"lambda{lam}" / "summary.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        key = row["variant"], int(row["steps"])
        if key in grouped or int(row["mesh_n"]) != mesh or float(row["lambda"]) != lam or int(row["repeats"]) != 3:
            raise ValueError(f"Inconsistent summary in {path}")
        grouped[key] = float(row["total_median_s"]), float(row["m_L2"])
    if set(grouped) != {(name, step) for name, *_ in METHODS for step in STEPS}:
        raise ValueError(f"Incomplete summary in {path}")
    return grouped


def time_ticks(mesh, archive, values):
    if archive:
        return [4, 6, 8, 10, 12] if mesh == 8 else [50, 70, 100, 150]
    # Keep the two panels in a column on the same physical time scale.
    lo, hi = min(values), max(values)
    if lo <= 0 or not all(math.isfinite(v) for v in values):
        raise ValueError("Timings must be positive and finite")
    if lo == hi:
        return [lo]
    digits = max(2, math.ceil(-math.log10((hi-lo)/hi)) + 2)
    return [float(f"{lo * (hi/lo)**(i/3):.{digits}g}") for i in range(4)]


def main(data_dir=DATA, output_dir=OUTPUT):
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex="col", sharey=True, layout="constrained")
    cases = {(n, lam): load_case(data_dir, n, lam) for n in MESHES for lam in LAMBDAS}
    errors = [error for data in cases.values() for _, error in data.values()]
    legend_handles = []

    for row, lam in enumerate(LAMBDAS):
        for column, mesh in enumerate(MESHES):
            ax = axes[row, column]
            data = cases[mesh, lam]
            ax.set(xscale="log", yscale="log", ylim=(0.56 * min(errors), 2.0 * max(errors)))
            label = chr(ord("a") + row * len(MESHES) + column)
            ax.set_title(rf"({label}) $N_h={mesh}$, $\lambda/\mu={lam}$", pad=4)
            ax.set_xlabel("Solve time (s)", fontsize=9.3)
            ax.set_ylabel(r"$\|\mathbf{m}_h-\mathbf{m}\|_{L^2}$")
            ax.tick_params(axis="both", labelbottom=True, labelleft=True)
            ax.axhline(1e-5, color="#687787", linewidth=0.8, linestyle="--", zorder=2)
            ax.grid(which="major", color="#dce3ea", linewidth=0.55)
            ax.margins(x=0.13)
            times = [t for l in LAMBDAS for t, _ in cases[mesh, l].values()]
            ticks = time_ticks(mesh, data_dir.resolve() == DATA.resolve(), times)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())

            for method, label, color, marker in METHODS:
                times, norms = zip(*(data[method, step] for step in STEPS))
                line, = ax.plot(times, norms, color=color, marker=marker, markersize=4.0,
                                linewidth=1.3, label=label, zorder=3)
                if row == column == 0:
                    legend_handles.append(line)
                for step, time, error in zip(STEPS, times, norms):
                    if mesh == 16 and step == 10 and method != "hu":
                        offset, ha, va = (5, 13), "left", "bottom"
                    elif mesh == 16 and step in (5, 10, 20):
                        offset, ha, va = ((-5, -5), "right", "top") if method == "hu" else ((5, 6), "left", "bottom")
                    elif method == "hu" and (mesh, lam, step) != (8, 1, 5):
                        offset = (-4.5, 4) if step == 5 else (-4.5, -4)
                        ha, va = "right", "bottom" if step == 5 else "top"
                    else:
                        offset, ha, va = (4.5, 4), "left", "bottom"
                    ax.annotate(str(step), (time, error), xytext=offset, textcoords="offset points",
                                ha=ha, va=va, color=color, fontsize=7.1, zorder=4)

    fig.legend(handles=legend_handles, loc="outside upper center", ncols=2, frameon=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"ps.fonttype": 42}):
        fig.savefig(output_dir / "hu_q2_work_precision.eps")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="root containing all four timing summaries")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="directory for rendered figures")
    args = parser.parse_args()
    main(args.data_dir.resolve(), args.output_dir.resolve())
