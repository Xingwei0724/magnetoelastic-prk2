"""Plot the three energy experiments directly from their saved TXT records."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#006d9c", "#af4933", "#158364", "#93539c"]
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5, "lines.markersize": 4,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dce3ea", "grid.linewidth": 0.55,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def read_txt(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader((line for line in stream if not line.startswith("#")),
                                   delimiter="\t"))


def values(rows, name):
    return np.array([float(row[name]) for row in rows])


def load_results(data, name):
    directory = data / name
    summaries = read_txt(directory / f"{name}_summary.txt")
    history = read_txt(directory / f"{name}_history.txt")
    cases = []
    for summary in summaries:
        rows = [row for row in history if row["case"] == summary["case"]]
        steps = int(summary["num_steps"])
        dt = float(summary["dt"])
        if len(rows) != steps + 1:
            raise ValueError(f"Incomplete trajectory: {name}, case {summary['case']}")
        if not np.allclose(values(rows, "time"), dt * np.arange(steps + 1)):
            raise ValueError("Time records do not match the stated time step")
        energy = values(rows, "total")
        components = values(rows, "exchange") + values(rows, "elastic") + values(rows, "kinetic")
        if not np.all(np.isfinite(energy)) or not np.allclose(
                energy, components, atol=1e-13, rtol=1e-13):
            raise ValueError("Invalid saved energy components")
        cases.append((summary, rows))
    print(f"Loaded {name}: {len(cases)} cases, {len(history)} time records.")
    return cases


def save_figure(fig, output, name):
    fig.savefig(output/name, bbox_inches="tight", pad_inches=0.05,
                metadata={"Creator": "Matplotlib: plot_energy.py"})
    plt.close(fig)


def plot_comparison(data, output):
    name = "prk2_bdf2_exchange"
    cases = load_results(data, name)
    methods = {summary["method"]: (summary, rows) for summary, rows in cases}
    if set(methods) != {"PRK2", "BDF2"} or len(cases) != 2:
        raise ValueError("The comparison figure expects one case for each method")
    if any(float(summary["kappa"]) != 0.0 for summary, _ in cases):
        raise ValueError("The exchange-energy comparison requires kappa=0")
    reference = methods["PRK2"][0]
    for key in ("n", "T", "num_steps", "dt", "A_ex", "alpha", "exchange_initial"):
        if not np.isclose(float(methods["BDF2"][0][key]), float(reference[key])):
            raise ValueError("The two methods use different comparison parameters")
    fig, (exchange_axis, increment_axis) = plt.subplots(
        1, 2, figsize=(7.6, 3.2), constrained_layout=True)
    for method, label, color, marker, style in (
            ("PRK2", "PRK2", COLORS[0], "o", "-"),
            ("BDF2", "Projected BDF2", COLORS[1], "s", "--")):
        summary, rows = methods[method]
        t = values(rows, "time")
        exchange_axis.semilogy(t, values(rows, "exchange"), color=color, linestyle=style,
                              marker=marker, label=label)
        increments = values(rows[1:], "exchange_increment")
        dt = float(summary["dt"])
        offset = -0.15 * dt if method == "PRK2" else 0.15 * dt
        # EPS requires opaque fills. Blend the original 0.88 opacity with white.
        fill = .88*np.asarray(matplotlib.colors.to_rgb(color)) + .12
        increment_axis.bar(t[1:] + offset, increments, width=0.26 * dt,
                           color=fill, label=label)
        if method == "BDF2":
            threshold = float(summary["resolved_increment_threshold"])
            for index in np.flatnonzero(increments > threshold):
                increment = increments[index]
                exponent = int(np.floor(np.log10(increment)))
                coefficient = increment / 10.0**exponent
                increment_axis.annotate(
                    rf"$+{coefficient:.2f}\times10^{{{exponent}}}$",
                    xy=(t[index + 1] + offset, increment), xytext=(0, 7),
                    textcoords="offset points", fontsize=9, ha="center", va="bottom",
                    arrowprops={"arrowstyle": "->", "lw": 0.8}, color=color)
                print(f"BDF2 step {index + 1}: dE_ex={increment:.12e}")

    increment_axis.set_yscale("symlog", linthresh=1e-6)
    increment_axis.axhline(0, color="black", linewidth=0.8)
    positive_max = max(float(summary["max_exchange_increment"]) for summary, _ in cases)
    if positive_max > 0.0:
        increment_axis.set_ylim(top=30 * positive_max)
    for axis, title, ylabel in (
            (exchange_axis, "(a) Exchange energy", r"$\mathcal{E}_{\mathrm{ex},h}^n$"),
            (increment_axis, "(b) Exchange-energy increments", r"$\Delta\mathcal{E}_{\mathrm{ex},h}^n$")):
        axis.set(title=title, xlabel=r"$t$", ylabel=ylabel)
        axis.legend(loc="upper right", frameon=False)
    save_figure(fig, output, name+".eps")


def plot_boundedness(data, output):
    cases = load_results(data, "energy_boundedness")
    short_time = min(float(summary["T"]) for summary, _ in cases)
    short = [(summary, rows) for summary, rows in cases if float(summary["T"]) == short_time]
    long_summary, long_rows = max(cases, key=lambda case: float(case[0]["T"]))
    if float(long_summary["T"]) <= short_time:
        raise ValueError("The long-time trajectory is missing")
    fig, axes = plt.subplots(1, 3, figsize=(8.15, 2.65), constrained_layout=True)
    for (summary, rows), color, marker in zip(short, COLORS, ("o", "s", "^", "D")):
        axes[0].semilogy(
            values(rows, "time"), values(rows, "total"),
            color=color, marker=marker, markersize=3.5,
            label=rf"$\Delta t={float(summary['dt']):g}$")
    time = values(long_rows, "time")
    total = values(long_rows, "total")
    axes[1].semilogy(time, total, color=COLORS[0], marker="o", markevery=10)
    axes[0].set_title(rf"(a) Time steps, $T={short_time:g}$")
    axes[1].set_title(
        rf"(b) Long-time run, $\Delta t={float(long_summary['dt']):g}$")
    plot_lambda(data, axes[2])
    for axis in axes:
        axis.set(xlabel=r"$t$", ylabel=r"$E_h^n$")
    axes[0].legend(loc="upper right", frameon=False, handlelength=1.5, labelspacing=.22)
    save_figure(fig, output, "prk2_energy_boundedness.pdf")


def plot_lambda(data, axis):
    cases = sorted(load_results(data, "lambda_consistency"), key=lambda case: float(case[0]["lam"]))
    axis.set_title(r"(c) Varying $\lambda$, $T=2$")
    for index, ((summary, rows), color, marker, style) in enumerate(zip(
            cases, COLORS, ("o", "s", "^", "D"), ("-", "--", "-.", ":"))):
        exponent = int(round(np.log10(float(summary["lam"]))))
        label = r"$\lambda=1$" if exponent == 0 else rf"$\lambda=10^{{{exponent}}}$"
        axis.plot(values(rows, "time"), values(rows, "total"),
                  color=color, marker=marker, linestyle=style,
                  markevery=(2*index, 8), markerfacecolor="white", label=label)
    axis.set_ylim(top=1.87)
    axis.legend(loc="upper right", ncol=2, frameon=False,
                handlelength=1.45, handletextpad=.25, columnspacing=.5)
