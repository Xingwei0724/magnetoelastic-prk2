"""Show the deformed y=3 material section inside the initial bar wireframe."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib import colors, cm
import numpy as np

STEPS = (125, 250, 500)
SCALE = 2000
INK = "#192c3e"


def load_grid(fields):
    with np.load(fields/"mesh.npz") as mesh:
        xyz, inv, count = np.unique(mesh["q2_xyz"].reshape(-1, 3).round(10),
                                    axis=0, return_inverse=True, return_counts=True)
        ell = float(mesh["ell_ex_m"])*1e9
        nodes = mesh["xyz"]
    shape = tuple(len(np.unique(x)) for x in xyz.T)
    assert shape == (81, 25, 25)
    # Interior Q1 nodes on y=3. Match these material points to the Q2 display grid.
    inside = (np.isclose(nodes[:, 1], 3.) & np.isclose(nodes[:, 2], 3.) &
              np.isin(nodes[:, 0].round(8), [2., 6., 10., 14., 18.]))
    indices = tuple(np.rint(nodes[inside, ::-1]*4).astype(int).T)
    assert inside.sum() == 5
    np.testing.assert_allclose(xyz.reshape(*shape, 3).transpose(2, 1, 0, 3)[indices],
                               nodes[inside])

    def load(case, step):
        with np.load(case/"fields"/f"step_{step:04d}.npz") as data:
            assert data["step"].item() == step
            time = float(data["time_ns"])
            m = data["m"]
            u = data["u_q2"].reshape(-1, 3)
        np.testing.assert_allclose(np.linalg.norm(m[inside], axis=1), 1., atol=1.e-12, rtol=0.)
        # Average all cell traces at each Q2 display point, including edge midpoints.
        avg = np.zeros_like(xyz)
        np.add.at(avg, inv.ravel(), u)
        u_pm = avg/count[:, None]*ell*1e3
        return time, u_pm.reshape(*shape, 3).transpose(2, 1, 0, 3), m[inside]

    return ell*xyz.reshape(*shape, 3).transpose(2, 1, 0, 3), indices, load


def project(points):
    view=np.array([.235,-1.,.365])
    view/=np.linalg.norm(view)
    up=np.cross(view,[1.,0.,0.])
    up/=np.linalg.norm(up)
    return points@np.array([np.cross(up,view),up]).T


def perimeter(a):
    return np.concatenate((a[0],a[1:,-1],a[-1,-2::-1],a[-2::-1,0]))

def frame(ax, ref, front):
    end = 0 if front else -1
    edges = [perimeter(ref[:,end])]
    for row in (0,-1):
        for col in (0,-1):
            half = ref.shape[1]//2
            edges.append(ref[row, :half+1, col] if front else ref[row, half:, col])
    for line in edges:
        ax.plot(*line.T, color="#708391" if front else "#97a7b2",
                lw=.54 if front else .48, zorder=4 if front else 0,
                solid_capstyle="round",solid_joinstyle="round",alpha=.84 if front else 1.)


def plot(fields, output):
    xyz, idx, load = load_grid(fields)
    mid=xyz.shape[1]//2
    assert np.all(idx[1]==mid)
    np.testing.assert_allclose(xyz[:,mid,:,1],xyz[-1,-1,-1,1]/2)
    plt.rcParams.update({"mathtext.fontset":"stix","font.family":"STIXGeneral",
                         "font.size":10,"pdf.fonttype":42})
    cmap=colors.LinearSegmentedColormap.from_list(
        "bar",plt.get_cmap("RdBu_r")(np.linspace(.09,.91,256)))
    norm=colors.Normalize(-1.4,.005)
    fig,axes=plt.subplots(2,3,figsize=(7.4,2.33))
    fig.subplots_adjust(left=.055,right=.89,bottom=.04,top=.85,wspace=.055,hspace=.055)
    # The full scan includes zero field. Select the two rows by load, not case number.
    cases = {}
    for path in fields.glob("case_*/case.json"):
        info = json.loads(path.read_text(encoding="utf8"))
        if info["method"] == "hu" and info["experiment"] == "direct":
            cases[round(info["field_mT"], 3)] = path.parent
    for i, field in enumerate((0.565, 1.319)):
        case = cases[field]
        _,u0,_=load(case,0)
        initial=xyz+1.e-3*u0
        ref=project(initial)
        for j,step in enumerate(STEPS):
            ax=axes[i,j]
            time,u,m=load(case,step)
            du=(u-u0)[:,mid]
            section=project(initial[:,mid]+1.e-3*SCALE*du)
            values=du[:,:,2]
            assert norm.vmin<=values.min()<=values.max()<=norm.vmax
            print(field,time,values.min(),values.max())
            frame(ax,ref,False)
            ax.pcolormesh(*section.transpose(2,0,1),values,shading="gouraud",
                          rasterized=True,norm=norm,cmap=cmap,zorder=1)
            ax.plot(*perimeter(section).T,color=INK,lw=.62,zorder=2)
            ax.plot(*perimeter(ref[:,mid]).T,color="#38444f",lw=.55,
                    dashes=(3,2.1),zorder=3,
                    path_effects=[effects.withStroke(linewidth=1.02,foreground="white")])
            frame(ax,ref,True)
            for center,vec in zip(section[idx[0],idx[2]],project(m)):
                ax.arrow(*(center-3.9*vec),*(7.8*vec),width=.65,head_width=2.0,
                         head_length=2.22,length_includes_head=True,zorder=5,
                         facecolor=INK,edgecolor="white",linewidth=.35)
            for part in (ref,section):
                assert part[...,0].min()>-2.2 and part[...,0].max()<68.3
                assert part[...,1].min()>-.6 and part[...,1].max()<25.8
            ax.set(xlim=(-2.2,68.4),ylim=(-.6,25.8),aspect="equal")
            ax.set_axis_off()
            if not i:
                ax.set_title(rf"$t={time:g}$ ns",fontsize=11,pad=5)
            if not j:
                ax.text(-.072,.5,f"{field:.3f} mT",rotation=90,
                        transform=ax.transAxes,ha="center",va="center",fontsize=9)
    cax=fig.add_axes([.918,.083,.015,.73])
    cb=fig.colorbar(cm.ScalarMappable(norm,cmap),cax=cax,ticks=np.linspace(-1.4,0,8))
    cb.ax.set_title(r"$\Delta u_z$ (pm)",pad=7)
    cb.outline.set_linewidth(.5)
    cb.ax.tick_params(labelsize=9,length=3)
    fig.savefig(output/"bar_direct_midplane.pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
