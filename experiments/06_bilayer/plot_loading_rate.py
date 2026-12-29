"""Paper figures: bilayer magnetization and bending, and post-loading histories."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import numpy as np
from check_loading_rate import FIGURE_RISE_TIMES, read, read_fixed, static_curvature
from plot_bending_3d import project
from plot_film_vectors import arrow, endpoint, BLUE, ORANGE

PALETTE = ("#006d9c", "#158364", "#af4933")
INK = "#213444"
MARKERS = ("o", "^", "s")
SCALE = 2000


def save(fig, out, name):
    fig.savefig(out/(name+".pdf"), dpi=430, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def histories(out, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.65), sharex=True)
    fig.subplots_adjust(left=.092, right=.982, bottom=.162, top=.875, hspace=.31, wspace=.26)
    mz, stress, curvature, comparison = axes.flat
    panels = [
        ("mz", r"(a)  Film-averaged $m_z$", r"$\langle m_z\rangle$"),
        ("dsxx_MPa", "(b)  Dynamic film stress", r"$\Delta\bar{\sigma}_{f,xx}$ (MPa)"),
        ("dkx_per_m", "(c)  Substrate curvature", r"$\Delta\kappa_x$ (m$^{-1}$)"),
    ]
    data, fixed = {}, {}
    for tr in FIGURE_RISE_TIMES:
        f = read(out, tr)
        data[tr] = f[f["since_ramp_ps"]>=0]
        fixed[tr] = read_fixed(out,tr,1,f)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e8", lw=.65)
        ax.set(xlim=(0,800), xticks=[0,200,400,600,800])
        ax.margins(y=.08)
    styles = {tr:dict(color=c,marker=marker,markevery=(20+20*i,100),
                      ms=3.6,mfc="white",mew=1.,lw=1.5)
              for i,(tr,c,marker) in enumerate(zip(FIGURE_RISE_TIMES,PALETTE,MARKERS))}
    for ax,(key,title,label) in zip((mz,stress,curvature),panels):
        for tr in FIGURE_RISE_TIMES:
            ax.plot(data[tr]["since_ramp_ps"],data[tr][key],
                    label=rf"$t_r={tr}$ ps", **styles[tr])
        ax.set(title=title, ylabel=label)
    mz.set(yticks=[-1,-.5,0,.5,1], ylim=(-1.08,1.08))
    fig.legend(*mz.get_legend_handles_labels(),loc="upper center",
               ncol=len(FIGURE_RISE_TIMES), frameon=False, handlelength=3.1, columnspacing=2.6)
    k_static = static_curvature(out,50,fixed[50])
    curvature.plot(fixed[50]["since_ramp_ps"],k_static,color=styles[50]["color"],
                   ls=(0,(4,2)),lw=1.45)
    curvature.set_title("(c)  Dynamic and static substrate curvature")
    for tr in (FIGURE_RISE_TIMES[0],FIGURE_RISE_TIMES[-1]):
        d = fixed[tr]
        comparison.plot(d["since_ramp_ps"],d["dsxx_MPa"],**styles[tr])
        comparison.plot(d["since_ramp_ps"],d["static_dsxx_MPa"],
                        color=styles[tr]["color"],ls=(0,(4,2)),lw=1.65)
    comparison.set(title="(d)  Dynamic and static film stress",
                   ylabel=stress.get_ylabel())
    comparison.sharey(stress)
    stress.set(yticks=[-4,0,4,8],ylim=(-5.,9.1))
    for ax in (curvature,comparison):
        ax.set_xlabel(r"Time after loading $t-t_r$ (ps)")
    handles = [Line2D([],[],color=INK,lw=1.6,label="Dynamic (PRK2–CN)"),
               Line2D([],[],color=INK,lw=1.6,ls=(0,(4,2)),label=r"Static elasticity at fixed $\mathbf{m}_h^n$")]
    fig.legend(handles=handles,ncol=2,loc="lower center",frameon=False,handlelength=3.)
    save(fig,output,"bilayer_rate_response")


def surfaces(out, output):
    n = len(FIGURE_RISE_TIMES)
    fig, axes = plt.subplots(2,n,figsize=(2.6*n+1.40,4.65))
    fig.subplots_adjust(left=.055, right=.903, top=.91,bottom=.02,wspace=.015,hspace=.02)
    cmap = colors.LinearSegmentedColormap.from_list(
        "bar", plt.get_cmap("RdBu_r")(np.linspace(.09,.91,256)))
    norm = colors.Normalize(-65.,65.)
    for j,tr in enumerate(FIGURE_RISE_TIMES):
        for i,elapsed in enumerate([0,800]):
            ax = axes[i,j]
            with np.load(out/f"shape_{tr}_{elapsed}.npz") as data, \
                    np.load(out/f"midplane_{tr}_{elapsed}.npz") as mid:
                x, u = data["x_nm"], data["uz_pm"]
                hs, hf = float(data["hs_nm"]), float(data["hf_nm"])
                assert mid["t_ps"]==data["t_ps"]==tr+elapsed and data["Hy_mT"]==80.
                np.testing.assert_array_equal(mid["du"], data["du"])
                mid_z = hf/2+SCALE*.001*mid["uz_pm"]
            X,Y = np.meshgrid(x,x)
            z = np.array([-hs,0.,hf])[:,None,None]+SCALE*.001*u
            assert np.max(abs(u)) < norm.vmax and np.all(np.diff(z,axis=0)>0)
            assert np.all((z[1]<mid_z) & (mid_z<z[2]))
            faces = project(X,Y,z)
            px, py = faces[-1].transpose(2,0,1)
            a,b,c,d = faces[-1,:-1,:-1],faces[-1,:-1,1:],faces[-1,1:,1:],faces[-1,1:,:-1]
            for v,w in ((b-a,c-a),(c-a,d-a)):
                if np.min(v[...,0]*w[...,1]-v[...,1]*w[...,0])<=0:
                    raise ValueError(f"Projection overlap: ramp {tr}, elapsed {elapsed}")
            ax.pcolormesh(px,py,u[-1],shading="gouraud",norm=norm,cmap=cmap,rasterized=True)
            for edge in [faces[2,-1],faces[2,:,0]]:
                ax.plot(*edge.T,lw=.55,color=INK)
            for l in range(0,len(x),8):
                for line in (faces[2,l],faces[2,:,l]):
                    ax.plot(*line.T,color=INK,alpha=.19,lw=.34)
            for k,tones in enumerate([("#b5c9d8","#829caf"),("#f4bd76","#d09349")]):
                for side,tone in zip((faces[:,0],faces[:,:,-1]),tones):
                    ax.add_patch(Polygon(np.vstack((side[k],side[k+1,::-1])),facecolor=tone,
                                         edgecolor=INK,lw=.43,zorder=3))
            pos, moments, field = endpoint(out,tr,elapsed)
            ix, iy = np.searchsorted(x, pos[:,:2]).T
            np.testing.assert_allclose(np.column_stack([x[ix],x[iy]]),pos[:,:2])
            # Magnify the vertical displacement of each centre only. All vectors
            # use the same orthographic projection as the deformed geometry.
            centres = project(pos[:,0],pos[:,1],mid_z[iy,ix])
            directions = project(*moments.T)
            for centre, v in zip(centres, directions):
                arrow(ax,centre-62*v,124*v,BLUE,.84)
            origin = np.array([278.,232.])
            arrow(ax, origin, 226*project(*field), ORANGE,1.18)
            ax.text(439,381,r"$\mathbf{h}_a$",ha="left",va="center",color=ORANGE,fontsize=12)
            if j==0:
                ylab = r"$t=t_r$" if i==0 else r"$t=t_r+800$ ps"
                ax.text(-.075,.5,ylab,rotation=90,va="center",ha="center",transform=ax.transAxes)
            if i==0:
                ax.set_title(rf"$t_r={tr}$ ps",pad=3)
            if i==0 and j==0:
                origin=np.array([-515.,-343.])
                for v, name in zip(project(*np.eye(3)),"xyz"):
                    ax.annotate("",origin+129*v,origin,arrowprops=dict(arrowstyle="-|>", lw=.9,
                                color=INK, shrinkA=0,shrinkB=0,mutation_scale=7))
                    ax.text(*(origin+181*v),"$"+name+"$",ha="center",va="center",fontsize=10)
            ax.set(aspect="equal",xlim=(-570,570),ylim=(-455,455))
            if abs(py).max()>=455 or abs(faces[...,1]).max()>=455:
                raise ValueError("Clipped geometry")
            ax.set_axis_off()
    cb = fig.colorbar(cm.ScalarMappable(norm,cmap), cax=fig.add_axes([.913,.14,.015,.62]),
                      ticks=[-60,-30,0,30,60])
    cb.ax.set_title(r"$\Delta u_z$ (pm)", fontsize=10, pad=8)
    cb.outline.set_linewidth(.5)
    save(fig,output,"bilayer_magnetization_bending")



def plot_rates(out, output):
    plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":11,
                         "axes.titlesize":12,"pdf.fonttype":42,"legend.fontsize":11})
    histories(out, output)
    surfaces(out, output)
