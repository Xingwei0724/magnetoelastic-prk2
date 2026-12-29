"""Render the t=0, zero-traction FeCoSiB bar from the saved Hu field."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
import matplotlib.patheffects as effects
import numpy as np

def displacement_at_vertices(mesh, u_q2):
    """Average the cell traces at a vertex for the display mesh."""
    keys = mesh["displacement_vertex_keys"].ravel()
    samples = u_q2[:, mesh["q2_corner_indices"], :].reshape(-1, 3)
    values = np.zeros_like(mesh["xyz"])
    np.add.at(values, keys, samples)
    counts = np.bincount(keys, minlength=len(values))
    if np.any(counts == 0):
        raise ValueError("The displacement samples do not cover the display mesh")
    return values / counts[:, None]


SCALE = 10000


def initial_state(fields):
    case = fields/"case_01"
    data = json.loads((case/"case.json").read_text(encoding="utf8"))
    if data["method"] != "hu" or data["traction_Pa"] != 0:
        raise ValueError("Expected the Hu equilibrium with no end traction")
    with np.load(fields/"mesh.npz") as grid, np.load(case/"fields/step_0000.npz") as state:
        if state["time_ns"].item() != 0 or state["step"].item() != 0:
            raise ValueError("Expected the initial state")
        length = float(grid["ell_ex_m"])
        xyz = grid["xyz"]
        u = displacement_at_vertices(grid, state["u_q2"])
    order = np.lexsort(xyz.T)
    shape = tuple(len(np.unique(col)) for col in xyz.T[::-1])+(3,)
    points = xyz[order].reshape(shape)
    np.testing.assert_allclose(points[-1, -1, -1], [20., 6., 6.])
    return points*length*1.e9, u[order].reshape(shape)*length*1.e12


def project(points):
    # Orthographic view from +x, -y, +z. Use the same length scale on every axis.
    a, b = np.deg2rad([24, 27])
    c, s = np.cos(a), np.sin(a)
    camera = np.array([[c, s, 0], [-s*np.sin(b), c*np.sin(b), np.cos(b)]])
    return points @ camera.T


def faces(a):
    return a[-1, :, :], a[:, 0, :], a[:, :, -1]


def outline(ax, xy, **kwargs):
    # Draw each visible edge once so shared edges keep a single dash pattern.
    top, front, tip = faces(xy)
    for path in (top[0], top[-1], top[:, 0], top[:, -1],
                 front[0], front[:, 0], front[:, -1], tip[0], tip[:, -1]):
        ax.plot(*path.T, **kwargs)


def plot(fields, output):
    xyz, u = initial_state(fields)
    xy = project(xyz+1.e-3*SCALE*u)
    uy = u[..., 1]
    print("bar (nm)", xyz[-1, -1, -1], "u_y (pm)", uy.min(), uy.max())
    cmap = colors.LinearSegmentedColormap.from_list(
        "bar", plt.get_cmap("RdBu_r")(np.linspace(.09, .91, 256)))
    norm = colors.Normalize(-.15, .15)
    if abs(uy).max() > norm.vmax:
        raise ValueError("Displacement exceeds colour range")
    plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral",
                         "font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.3, 3.18))
    ax = fig.add_axes([.005, .015, .855, .97])
    ax.set_aspect("equal")
    ax.set_axis_off()
    for face, values in zip(faces(xy), faces(uy)):
        ax.pcolormesh(*face.transpose(2, 0, 1), values, shading="gouraud",
                      norm=norm, cmap=cmap, rasterized=True, zorder=1)
    outline(ax, xy, color="#223346", lw=.65, zorder=3)
    outline(ax, project(xyz), color="#414952", lw=.8, dashes=(4, 3), zorder=4,
            path_effects=[effects.withStroke(linewidth=1.35, foreground="white")])
    # Uniform initial magnetization along +x on the upper face.
    ink = "#172731"
    halo = [effects.withStroke(linewidth=2.8, foreground="white")]
    for i in (8, 19, 30):
        center = xy[-1, 6, i]
        half = 4.8 * project(np.array([1., 0., 0.]))
        ax.annotate("", xy=center+half, xytext=center-half, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", lw=1.45, color=ink,
                                    mutation_scale=13, path_effects=halo))
    ax.text(*(xy[-1, 6, 19]+[0, 1.1]), r"$\mathbf{m}_0$", fontsize=13,
            ha="center", va="bottom", color=ink, path_effects=halo, zorder=7)
    for label, anchor, pos in (("Clamped end", xy[-1, 6, 0], (6, 27)),
                               ("Free end", xy[-1, 6, -1], (72, 18))):
        ax.annotate(label, xy=anchor, xytext=pos, color=ink, ha="center",
                    va="bottom", zorder=7, arrowprops=dict(arrowstyle="-",
                    color=ink, lw=.8, shrinkB=0, path_effects=halo))
    # Coordinate triad in the same projection as the mesh.
    origin = np.array([5., -10.8])
    for vec, axis in zip(project(np.eye(3)), "xyz"):
        ax.annotate("", xy=origin+5.4*vec, xytext=origin,
                    arrowprops={"arrowstyle": "-|>", "lw": .95, "color": "#1e2730",
                                "shrinkA": 0, "shrinkB": 0})
        ax.text(*(origin+7.5*vec), "$"+axis+"$", ha="center", va="center", fontsize=12)
    ax.set_xlim(-1, 87)
    ax.set_ylim(-15, 31)
    cax = fig.add_axes([.892, .13, .022, .72])
    cb = fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax, ticks=np.linspace(-.15, .15, 7))
    cb.outline.set_linewidth(.5)
    cb.ax.set_title(r"$u_y$ (pm)", pad=7)
    fig.savefig(output/"bar_initial_magnetostriction_3d.pdf", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
