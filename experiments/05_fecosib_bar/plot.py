"""Plot the FeCoSiB field and transverse-traction scans from their TXT files."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#333333", "#006d9c", "#af4933", "#d55e00", "#cc79a7"]
LINE_STYLES = ("-", "--", "-.")


def read_txt(path, method=None):
    with path.open(encoding="utf-8") as stream:
        settings = json.loads(stream.readline()[2:])
        rows = list(csv.DictReader((line for line in stream if not line.startswith("#")),
                                   delimiter="\t"))
    if not settings["complete"]:
        raise ValueError(f"Incomplete experiment: {path}")
    for row in rows:
        for key in row.keys()-{"method"}:
            row[key] = float(row[key])
    method = method or ("hu" if any(row["method"] == "hu" for row in rows) else "q2")
    rows = [row for row in rows if row["method"] == method]
    if not rows:
        raise ValueError(f"No {method} results in {path}")
    return settings, rows


def mean_components(settings, rows, experiment, output):
    control = "field_mT" if experiment == "direct" else "traction_Pa"
    loads = sorted({row[control] for row in rows})
    figure, axes = plt.subplots(2, 3, figsize=(9.4, 4.8), sharex=True, layout="constrained")
    handles = []
    for i, component in enumerate("xyz"):
        for j, load in enumerate(loads):
            history = sorted((row for row in rows if row[control] == load),
                             key=lambda row: row["time_ns"])
            times = [row["time_ns"] for row in history]
            style = dict(color=COLORS[j % len(COLORS)],
                         linestyle=LINE_STYLES[j % len(LINE_STYLES)])
            if experiment == "direct":
                label = rf"$\mu_0 H_{{\rm phys}}={load:.3f}\,\mathrm{{mT}}$" if load else r"$\mu_0 H_{\rm phys}=0$"
            else:
                label = rf"$b={load:g}\,\mathrm{{Pa}}$" if load else r"$b=0$"
            line, = axes[0, i].plot(times, [row["m_"+component] for row in history],
                                   label=label, **style)
            axes[1, i].plot(times, [row["u_"+component] for row in history], **style)
            if i == 0:
                handles.append(line)
        axes[0, i].set_ylabel(rf"$\langle m_{component}\rangle$")
        axes[1, i].set_ylabel(rf"$\langle u_{component}\rangle$")
        for j in range(2):
            axis = axes[j, i]
            low, high = axis.get_ylim()
            padding = max((high-low)*.02, max(abs(low), abs(high))*1e-5, 1e-15)
            axis.set_ylim(low-padding, high+padding)
            if j == 1:
                axis.set_xlabel(r"$t$ (ns)")
                axis.set_xticks([settings["time_ns"] * k / 4 for k in range(5)])
            axis.set_xlim(0, settings["time_ns"])
            axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
            axis.grid(color="#dce3ea", linewidth=.55)
            axis.set_title(f"({chr(97+3*j+i)})", pad=4)
    if experiment == "inverse_transverse":
        axes[0, 0].set_ylim(.99, 1.01)
        mean = rows[0]["u_x"]
        half_range = max(abs(mean)*.05, 1e-10)
        axes[1, 0].set_ylim(mean-half_range, mean+half_range)
    figure.legend(handles=handles, loc="outside upper center", ncol=len(loads),
                  handlelength=3, frameon=False)
    name = "bar_direct_response.eps" if experiment == "direct" else "bar_inverse_response.eps"
    with plt.rc_context({"ps.fonttype": 42}):
        figure.savefig(output/name, bbox_inches="tight")
    plt.close(figure)


def plot(data, output):
    plt.rcParams.update({"font.size": 10, "legend.fontsize": 10, "pdf.fonttype": 42,
                         "axes.formatter.use_mathtext": True, "lines.linewidth": 1.5})
    for experiment in ("direct", "inverse_transverse"):
        settings, rows = read_txt(data/(experiment+".txt"), "hu")
        mean_components(settings, rows, experiment, output)
