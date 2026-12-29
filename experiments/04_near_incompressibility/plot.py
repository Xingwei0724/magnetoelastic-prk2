"""Plot the field errors and normal-traction jumps in the lambda scan."""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogFormatterSciNotation, LogLocator

HERE = Path(__file__).resolve().parent
ARCHIVED_SCAN = HERE.parents[1] / "reference_data/04/comparison_n16.txt"
FIGURE_OUTPUT = Path.cwd() / "results/figures"


def main(input_path=ARCHIVED_SCAN, output_dir=FIGURE_OUTPUT):
    with input_path.open(encoding="utf-8") as stream:
        lines = stream.readlines()
    metadata = "".join(line for line in lines if line.startswith("#"))
    match = re.search(r"\bmu\s*=\s*([^;\s]+)", metadata)
    if not match or not float(match[1]) > 0:
        raise ValueError("The lambda scan requires a positive mu in the input header")
    mu = float(match[1])
    rows = list(csv.DictReader((line for line in lines if not line.startswith("#")), delimiter="\t"))
    methods = [method for method in ("hu", "q2") if any(row["backend"]==method for row in rows)]
    n = int(rows[0]["mesh_n"])
    final_time = float(rows[0]["T"])
    steps = int(rows[0]["steps"])
    if any(int(row["mesh_n"]) != n or float(row["T"]) != final_time
           or int(row["steps"]) != steps for row in rows):
        raise ValueError("The lambda scan requires fixed N, T, and number of steps")
    lambdas = sorted({float(row["lambda"]) for row in rows})
    amplitudes = sorted({float(row["shear_amplitude"]) for row in rows})
    line_styles = ["--", "-", ":", "-."]
    styles = {
        "hu": dict(marker="o", color="#006d9c", label=r"Hu $k=2$"),
        "q2": dict(marker="s", color="#af4933", label=r"Continuous $Q_2$"),
    }
    quantities = [
        ("u_L2", r"$\|\mathbf{u}_h-\mathbf{u}_\lambda\|_{L^2}$", "(a) Displacement error"),
        ("sigma_dev_L2", r"$\|\operatorname{dev}(\sigma_h-\sigma_\lambda)\|_{L^2}$", "(b) Deviatoric stress error"),
        ("pressure_L2", r"$\|p_h-p\|_{L^2}$", "(c) Pressure error"),
        ("m_L2", r"$\|\mathbf{m}_h-\mathbf{m}\|_{L^2}$", "(d) Magnetization error"),
        ("traction_jump_weighted_L2", r"$J_h$", "(e) Interior normal-traction jump"),
    ]
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), layout="constrained")
    jump_fig, jump_axis = plt.subplots(figsize=(5.0, 3.1))
    for axis, (key, label, title) in zip([*axes.flat, jump_axis], quantities):
        scale = 1.0 if axis is jump_axis else mu
        for index, amplitude in enumerate(amplitudes):
            for method in methods:
                selected = sorted((row for row in rows if row["backend"]==method
                                   and float(row["shear_amplitude"])==amplitude),
                                  key=lambda row:float(row["lambda"]))
                linestyle = "-" if len(amplitudes) == 1 else line_styles[index % len(line_styles)]
                style = dict(styles[method], linestyle=linestyle)
                if len(amplitudes) > 1:
                    style["label"] += f", shear={amplitude:g}"
                axis.loglog([float(row["lambda"]) / scale for row in selected],
                            [float(row[key]) for row in selected], linewidth=1.3, markersize=4, **style)
        axis.set_xticks([lam / scale for lam in lambdas])
        axis.xaxis.set_major_formatter(LogFormatterMathtext())
        if key in ("u_L2", "sigma_dev_L2"):
            axis.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            axis.yaxis.set_minor_formatter(LogFormatterSciNotation(
                minor_thresholds=(float("inf"), float("inf"))))
            axis.tick_params(axis="y", which="minor", labelsize=8)
        axis.tick_params(axis="x", which="minor", labelbottom=False)
        axis.set_xlabel(r"Lamé parameter $\lambda$" if axis is jump_axis else r"Lamé ratio $\lambda/\mu$", fontsize=9.3)
        axis.set_ylabel(label)
        axis.set_title(title, pad=4)
        axis.grid(True, which="major", color="#dce3ea", linewidth=0.55)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"ps.fonttype": 42}):
        fig.savefig(output_dir / "hu_q2_comparison.eps")
    plt.close(fig)
    plt.close(jump_fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVED_SCAN, help="lambda-scan data file")
    parser.add_argument("--output-dir", type=Path, default=FIGURE_OUTPUT, help="directory for rendered figures")
    args = parser.parse_args()
    main(args.input.resolve(), args.output_dir.resolve())
