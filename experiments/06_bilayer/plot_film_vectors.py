"""Magnetization traces and arrows for Figure 11."""
import numpy as np
from check_loading_rate import read

BLUE, ORANGE = "#075789", "#c24d0c"


def endpoint(out, ramp, elapsed=0):
    row = read(out,ramp)[ramp+elapsed]
    with np.load(out/f"shape_{ramp}_{elapsed}.npz") as f:
        assert f["t_ps"] == ramp+elapsed and f["Hy_mT"] == row["Hy_mT"] == 80.
        assert f["hf_nm"] == 5. and f["hs_nm"] == 50.
        xyz, m = f["coords"], f["m"]
    np.testing.assert_allclose(np.linalg.norm(m,axis=1),1,atol=1.e-12,rtol=0)
    n, nf = int(row["n"]), int(row["nf"])
    idx = np.lexsort(np.round(xyz.T,12))
    nodes = xyz[idx].reshape(nf+1,n+1,n+1,3)
    mag = m[idx].reshape(nf+1,n+1,n+1,3)
    grid = np.linspace(-8.,8.,n+1)
    z,y,x = np.meshgrid(np.linspace(0.,.1,nf+1),grid,grid,indexing="ij")
    np.testing.assert_allclose(nodes,np.stack((x,y,z),axis=-1),atol=1.e-12)
    # Use the Q1 trace for the arrows and volume quadrature for the mean.
    mid = mag[nf//2:(nf+1)//2+1].mean(axis=0)
    w, wz = np.ones(n+1), np.ones(nf+1)
    w[[0,-1]] = .5
    wz[[0,-1]] = .5
    avg = np.einsum("k,i,j,kijc->c",wz,w,w,mag)/(w.sum()**2*wz.sum())
    np.testing.assert_allclose(avg,[row[k] for k in ("mx","my","mz")],atol=2.e-12,rtol=0)
    field = np.array([row["Hx_mT"],row["Hy_mT"],0.])
    field /= np.linalg.norm(field)
    assert n%4 == 0
    points = slice(n//4,n,n//4)
    samples = mid[points,points].reshape(9,3)
    pos = nodes.mean(axis=0)[points,points].reshape(9,3)*50.
    return pos, samples, field


def arrow(ax, p, v, color, k=1.):
    ax.arrow(*p,*v,width=16*k,head_width=64*k,head_length=57*k,
             length_includes_head=True,facecolor=color,edgecolor="white",lw=.5,zorder=4)
