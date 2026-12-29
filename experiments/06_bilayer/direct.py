"""Self-consistent stationary field scan and film-thickness comparison."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
import csv
import hashlib
import json
import sys

from scipy.sparse.linalg import splu
from scipy import sparse
import numpy as np
import dolfinx
import basix
from petsc4py import PETSc
from bilayer import Bilayer
import initial_data as p

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ["BILAYER_RESULTS"])
FIELDS = tuple(range(0, 81, 5))
TOL = 1.e-9


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows or not np.isfinite([list(r.values()) for r in rows]).all():
        raise ValueError(f"Empty or nonfinite rows for {path}")
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metadata(path, **params):
    sources = [HERE/file for file in ("initial_data.py", "bilayer.py", "magnetic.py", "direct.py")]
    if Path(sys.argv[0]).resolve() not in sources:
        sources.append(Path(sys.argv[0]).resolve())
    sources += list((HERE.parents[1]/"src"/"elements").glob("hu_k2_cuboid*.py"))
    data = dict(settings=params, span_m=p.SPAN*p.HS, substrate_m=p.HS,
                film=p.FILM, substrate=p.BASE, kappa=p.KAPPA, alpha=p.ALPHA,
                ms_Apm=p.MS, A_Jpm=p.A, bias_mT=p.BIAS, time_unit_s=p.TIME,
                dolfinx=dolfinx.__version__, basix=basix.__version__,
                petsc=PETSc.Sys.getVersion(), numpy=np.__version__,
                sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def normalize(m):
    return m/np.linalg.norm(m, axis=1)[:, None]


def equilibrate(b, hy):
    # Solve m x H_eff = 0 with a projected, exchange-preconditioned iteration.
    # Each field starts on the positive bias branch. This is not a time integration.
    h = p.field(hy)
    mass = b.mag.mass[:, None]
    stiffness = b.mag.exchange*b.mag.stiffness
    pc = splu((stiffness+sparse.diags(np.linalg.norm(h)*mass[:, 0])).tocsc())
    m = np.tile(h/np.linalg.norm(h), (len(mass), 1))
    for it in range(31):
        s, u = b.static(m)
        load = b.coupling(m, b.film_stress(s)) + mass*h - stiffness@m
        residual = load - (load*m).sum(axis=1)[:, None]*m
        torque = np.max(np.linalg.norm(residual/mass, axis=1))/np.linalg.norm(h)
        if torque < TOL:
            if b.residual > 1.e-7:
                raise ArithmeticError(f"Large static residual: {b.residual}")
            return m, s, u, it, torque
        d = pc.solve(residual)
        m = normalize(m + d - (d*m).sum(axis=1)[:, None]*m)
    raise ArithmeticError(f"Unconverged equilibrium at {hy} mT: {torque}")


def compare(b, m, s, u, ref):
    sig, k, rms = b.observation(b.film_stress(s), u)
    ds, dk = sig-ref[0], k-ref[1]
    st, corr = p.invert(dk, b.ratio)
    mean = b.mag.mass @ m/b.mag.mass.sum()
    row = dict(n=b.n, ns=b.ns, nf=b.nf, ratio=b.ratio, Hx_mT=p.BIAS,
               mx=mean[0], my=mean[1], mz=mean[2], fit_rms_pm=rms*1.e12,
               sxx_MPa=sig[0]/1.e6, syy_MPa=sig[1]/1.e6, kx_per_m=k[0], ky_per_m=k[1],
               dsxx_MPa=ds[0]/1.e6, dsyy_MPa=ds[1]/1.e6, dkx_per_m=dk[0], dky_per_m=dk[1],
               unit_error=np.max(abs(np.linalg.norm(m, axis=1)-1.)))
    if row["unit_error"] > 1.e-12:
        raise ArithmeticError("Nodal length check failed")
    # At the reference field the relative difference is undefined. Store a flag.
    denom = np.linalg.norm(ds)
    row.update(stoney_x_MPa=st[0]/1.e6, stoney_y_MPa=st[1]/1.e6,
               corrected_x_MPa=corr[0]/1.e6, corrected_y_MPa=corr[1]/1.e6,
               relative_defined=int(denom > 0),
               stoney_rel=np.linalg.norm(st-ds)/denom if denom else 0.,
               corrected_rel=np.linalg.norm(corr-ds)/denom if denom else 0.)
    return row
