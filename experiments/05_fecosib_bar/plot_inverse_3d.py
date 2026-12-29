"""Internal m_z slice of the FeCoSiB bar, from the saved inverse-effect snapshots."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm

INK = "#1e2a35"


def project(x, y, z):
    # Orthographic camera rolled to keep the x axis horizontal.
    d = np.array([.45, -.44, np.sqrt(1-.45**2-.44**2)])
    up = np.cross(d, [1., 0., 0.])
    up /= np.linalg.norm(up)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1) @ np.array([np.cross(up, d), up]).T


def frame(ax, X, Y, h):
    # Keep the lower half transparent. The interior slice occludes its rear edges.
    ax.plot(*project([0,X,X,0,0], [0,0,Y,Y,0], 0).T, color="#63707b", lw=.6, zorder=0)
    for x in (0,X):
        for y in (0,Y):
            ax.plot(*project(x,y,[0,h]).T, color="#63707b", lw=.6, zorder=0)
    style = dict(color="#485462", lw=.72, dashes=(4, 3), zorder=4)
    ax.plot(*project([0,X,X,0,0], [0,0,Y,Y,0], 2*h).T, **style)
    for x in (0,X):
        for y in (0,Y):
            ax.plot(*project(x,y,[h,2*h]).T, **style)


def plot(fields, output):
    with np.load(fields/"mesh.npz") as grid:
        ell = grid["ell_ex_m"].item()*1.e9
        coords = grid["xyz"].reshape(13, 13, 41, 3)
        z, y, x = np.indices((13, 13, 41))
        np.testing.assert_allclose(coords, np.stack([x,y,z], axis=-1)/2)
    X, Y, h = np.array([20., 6., 3.])*ell
    xn, yn = coords[6,0,:,0]*ell, coords[6,:,0,1]*ell
    plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix",
                         "font.size":12, "pdf.fonttype":42})
    fig = plt.figure(figsize=(8.3, 7.6))
    cmap = plt.get_cmap("RdBu_r")
    norm = colors.Normalize(-7.5, 7.5)
    for j, b in enumerate([0, 50, 100]):
        folder = fields/f"case_0{j+1}"
        meta = json.loads((folder/"case.json").read_text(encoding="utf8"))
        assert meta["method"] == "hu" and meta["traction_Pa"] == b
        with np.load(folder/"fields/step_0500.npz") as data:
            assert data["step"].item() == 500 and np.isclose(data["time_ns"].item(), 1.)
            field = data["m"].reshape(13,13,41,3)[6,:,:,2]*1.e6
        assert np.max(np.abs(field)) < norm.vmax
        mid = field[:,20]
        assert np.all(np.diff(mid)>0) and mid.min() < 0 < mid.max()
        root = np.interp(0., mid, yn)
        print(f"{b} Pa, z={h:.6f} nm, x={X/2:.6f} nm, y_zero={root:.6f} nm")
        xf, yf = np.linspace(0,X,481), np.linspace(0,Y,145)
        mx = np.array([np.interp(xf,xn,row) for row in field])
        mz = np.array([np.interp(yf,yn,col) for col in mx.T]).T
        sx, sy = project(xf[None,:], yf[:,None], h).transpose(2,0,1)
        ax = fig.add_axes([.002,.66-j*.300,.895,.301])
        ax.set_aspect("equal")
        ax.set_axis_off()
        frame(ax, X, Y, h)
        ax.pcolormesh(sx, sy, mz, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
        ax.contour(sx, sy, mz, levels=[0.], colors="black", linewidths=1.1, zorder=5)
        ax.plot(*project([0,X,X,0,0],[0,0,Y,Y,0],h).T, color=INK, lw=.7)
        ax.plot(*project(X/2,[0,Y],h).T,color="#25343f",lw=.9,dashes=(1.3,2), zorder=5)
        point = project(X/2,root,h)
        ax.plot(*point,"o",ms=5.8,mec="white",mew=.85,mfc="black", zorder=6)
        ax.annotate(r"$(x_0,y_0)$", point, xytext=(7,5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=14, color=INK, zorder=7)
        ax.text(-8.5,14.9,rf"$b={b}$ Pa",ha="right",va="center",fontsize=14)
        for v in (0.,Y/2,Y):
            t = project(0,v,h)
            ax.plot([t[0]-.54,t[0]],[t[1],t[1]],lw=.6,color=INK)
            ax.text(t[0]-.85,t[1],f"{v:.2f}" if v else "0",ha="right",va="center",fontsize=11,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.5))
        ax.text(-7.4,25.3,r"$y$ (nm)",ha="center",va="center",fontsize=12)
        for v in np.linspace(0,X,5):
            t = project(v,0,0)
            ax.plot([t[0],t[0]],[t[1],t[1]-.5],color=INK,lw=.6)
            if j==2:
                ax.text(t[0],t[1]-.9,f"{v:.2f}" if v else "0",ha="center",va="top",fontsize=12)
        if j==2:
            ax.text(project(X/2,0,0)[0],-4.3,r"$x$ (nm)",ha="center",va="top",fontsize=13)
        ax.set_xlim(-22,68)
        ax.set_ylim(-.9,28.3)
    cax = fig.add_axes([.906,.153,.019,.70])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=np.arange(-7.5,7.6,2.5))
    cb.ax.set_title(r"$m_z$" + "\n" + r"$\times10^{-6}$",fontsize=13,pad=6)
    cb.outline.set_linewidth(.55)
    fig.savefig(output/"bar_inverse_3d.pdf", dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
