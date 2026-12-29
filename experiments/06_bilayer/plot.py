"""Plot the FeCoSiB bilayer field and thickness scans from the saved TSV files."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np


BLUE, ORANGE, INK = "#0072B2", "#C84E00", "#203140"
FIELD = r"$\mu_0 H_y$ (mT)"


def read_scan(path, abscissa, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        lines = (s for s in stream if s.strip() and not s.lstrip().startswith("#"))
        reader = csv.DictReader(lines, delimiter="\t")
        names = (abscissa, *columns)
        missing = set(names).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No data in {path}")
    values = {name: np.array([float(row[name]) for row in rows]) for name in names}
    if not all(np.isfinite(column).all() for column in values.values()):
        raise ValueError(f"Non-finite plotting data in {path}")
    order = np.argsort(values[abscissa], kind="stable")
    return {name: column[order] for name, column in values.items()}


def schematic(ax):
    ax.set_title("(a)  Bilayer geometry")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    # Oblique projection of the square footprint, with exaggerated thicknesses.
    origin = np.array([.04, .55])
    x, y, z = np.array([.51, -.19]), np.array([.29, .30]), np.array([0., 1.])
    top = np.array([origin, origin+x, origin+x+y, origin+y])
    for level, depth, front, side in (
        (.08, .18, "#C2D7E7", "#91B2CA"),
        (0., .08, "#F3AD72", "#D98949"),
    ):
        rim = top - level*z
        for edge, color in ((rim[:2], front), (rim[1:3], side)):
            ax.fill(*np.vstack((edge, edge[::-1]-depth*z)).T,
                    facecolor=color, edgecolor=INK, lw=.8)
    ax.fill(*top.T, facecolor="#FFE1C3", edgecolor=INK, lw=.8)
    center = top.mean(axis=0)
    window = center + .5*(top-center)
    ax.fill(*window.T, facecolor="#FFF3E6", edgecolor=INK, ls="--", lw=.85)
    ax.text(*center, r"$W$", ha="center", va="center")
    ax.text(*(origin+.5*x-.17*z), "Substrate", rotation=-19,
            ha="center", va="center")
    ax.annotate("FeCoSiB", origin+.12*x+.27*y, (.02, .78),
                arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.annotate(r"$z=0$", origin+.16*x-.08*z, (.04, .14),
                arrowprops=dict(arrowstyle="-", color=INK, lw=.8, shrinkB=0))
    for height in (0., .08, .26):
        ax.plot([.84, .91], [top[2, 1]-height]*2, color=INK, lw=.75)
    ax.plot([.885]*2, [top[2, 1], top[2, 1]-.26], color=INK, lw=.75)
    for depth, name in ((.04, "f"), (.17, "s")):
        ax.text(.925, top[2, 1]-depth, rf"$h_{name}$", va="center")
    base = np.array([.815, .105])
    for vec, name in zip((.25*x, .25*y, .125*z), "xyz"):
        ax.annotate("", base+vec, base, arrowprops=dict(
            arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0))
        ax.text(*(base+1.26*vec), f"${name}$", ha="center", va="center")


def plot_scans(results, output):
    settings = json.loads((results/"held_field.json").read_text())["settings"]
    field = read_scan(results/"field.txt", "Hy_mT",
                      ("dkx_per_m", "dky_per_m", "dsxx_MPa", "dsyy_MPa",
                       "stoney_x_MPa", "stoney_y_MPa"))
    thickness = read_scan(results/"thickness.txt", "ratio", ("stoney_rel", "corrected_rel"))
    np.testing.assert_allclose(thickness["ratio"], settings["ratios"])
    np.testing.assert_allclose(field["Hy_mT"], settings["fields_mT"])
    np.testing.assert_allclose(read_scan(results/"field.txt", "Hy_mT", ("ratio",))["ratio"],
                               settings["field_ratio"])
    fig, (diagram, stress, error) = plt.subplots(
        1, 3, figsize=(10.4, 3.0), width_ratios=(.87, 1.19, 1.), layout="constrained")
    fig.get_layout_engine().set(w_pad=.10, h_pad=.09, hspace=.04, wspace=.04)
    schematic(diagram)
    for ax in (stress, error):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E6EA", linewidth=.75)
        ax.margins(x=.04, y=.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False)
        ax.spines[["top", "right"]].set_visible(False)

    for component, color, marker in (("x", BLUE, "o"), ("y", ORANGE, "s")):
        index = component*2
        symbol = rf"\Delta\bar{{\sigma}}_{{f,{index}}}"
        direct_label = "$"+symbol+r"^{\mathrm{PRK2–CN}}$"
        stoney_label = "$"+symbol+r"^{\mathrm{St}}$"
        stress.plot(field["Hy_mT"], field[f"ds{index}_MPa"], color=color,
                    label=direct_label, linewidth=2.0)
        stress.plot(field["Hy_mT"], field[f"stoney_{component}_MPa"],
                    linestyle="--", color=color, marker=marker, markerfacecolor="white",
                    markeredgewidth=1.25, label=stoney_label)
    stress.set(title="(b)  Film stress change", xlabel=FIELD)
    stress.set_ylabel(r"$\Delta\bar{\sigma}_{f,xx},\,\Delta\bar{\sigma}_{f,yy}$ (MPa)")
    stress.set_xticks([0,20,40,60,80])
    stress.set_yticks([-4,-2,0,2,4])
    stress.legend(ncol=2, fontsize=11, columnspacing=.9, handletextpad=.45,
                  loc="center", bbox_to_anchor=(.60,.5), handlelength=1.9)

    error.plot(thickness["ratio"], 100*thickness["stoney_rel"],
               color=INK, marker="o", label="Stoney")
    r = thickness["ratio"]
    error.set_xscale("log")
    error.set_xticks(r, [f"{v:g}" for v in r])
    error.xaxis.set_minor_locator(NullLocator())
    error.set_xlim(.0035, .145)
    error.set_ylim(0, 12.5)
    error.set_yticks([0, 3, 6, 9, 12])
    for x, y in zip(r, 100*thickness["stoney_rel"]):
        error.annotate(f"{y:.2f}", (x,y), xytext=(-11 if x == .05 else 0, 7),
                       textcoords="offset points", ha="center", color=INK)
    error.set(title=r"(c)  Film stress at $\mu_0 H_y=80$ mT", xlabel=r"Thickness ratio $h_f/h_s$",
              ylabel="Relative difference (%)")
    fig.savefig(output/"stoney_bilayer.pdf", dpi=320, bbox_inches="tight")
    plt.close(fig)


def plot_constant(results, output):
    plt.rcParams.update({"font.size": 10, "legend.fontsize": 9, "axes.titlesize": 11,
                         "axes.titlepad": 9, "axes.labelpad": 5, "legend.frameon": False,
                         "axes.formatter.use_mathtext": True, "lines.linewidth": 1.6,
                         "lines.markersize": 5, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    plot_scans(results, output)
