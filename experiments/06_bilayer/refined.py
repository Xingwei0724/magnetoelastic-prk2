"""Section 6.6, uniform refinement in all three directions, original 1 ps step."""
import argparse
import hashlib
import resource
import subprocess
import sys
import time
from pathlib import Path

import direct
import held_field
import loading_rate
import numpy as np
from check_loading_rate import FIGURE_RISE_TIMES
from direct import Bilayer, RESULTS, compare, metadata, write, equilibrate
from thin_field import RATIOS, FIELD_RATIO, FIELDS

MESH = (16, 6, 2)
OUT = RESULTS
HERE = Path(__file__).resolve().parent
START = time.perf_counter()


def progress(*msg):
    print(f"{time.perf_counter()-START:.1f}s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB", *msg, flush=True)


def held(r, fields):
    folder = OUT/"cases"/f"r{r:g}"
    b = Bilayer(*MESH,r)
    try:
        progress("mesh",r,b.nd,b.nu,len(b.coords))
        for hy in fields:
            stem = folder/f"h{hy}"
            if (stem/"end.txt").exists():
                continue
            m0, s0, u0, it, torque = equilibrate(b,hy)
            sig0, k0, _ = b.observation(b.film_stress(s0),u0)
            progress("equilibrium",r,hy,it,torque,b.residual)
            (m,s,u),history,diag = held_field.trajectory(b,hy,1.,800)
            sig, k, _ = b.observation(b.film_stress(s),u)
            zero = np.zeros(2)
            row = compare(b,m,s,u,(zero,zero))
            row.update(diag)
            ref = compare(b,m0,s0,u0,(zero,zero))
            ref.update(Hy_mT=hy,iterations=it,torque_rel=torque,static_residual=b.residual)
            write(stem/"history.txt",history)
            write(stem/"stationary.txt",[ref])
            write(stem/"end.txt",[row])
            progress("held",r,hy,sig/1.e6,k,diag['max_cn_gap'])
    finally:
        b.close()


def transient(tr):
    out = OUT/"fixed_m"
    out.mkdir(exist_ok=True,parents=True)
    b = Bilayer(*MESH,.1)
    try:
        m,s,u,it,torque=equilibrate(b,0.)
        progress("bias",tr,it,torque)
        if tr==FIGURE_RISE_TIMES[0]:
            np.savez_compressed(out/"bias.npz",m=m,s=s,u=u,v=np.zeros_like(u))
        loading_rate.solve(b,(m,s,u),tr,1,out)
        progress("transient",tr,b.residual)
    finally:
        b.close()


def probe(r):
    b=Bilayer(*MESH,r)
    try:
        progress("mesh",b.nd,b.nu,len(b.coords))
        m,s,u,it,torque=equilibrate(b,0.)
        progress("equilibrium",it,torque,b.residual)
        for n in (1,20):
            (_,_,_),hist,d=held_field.trajectory(b,80.,1.,n)
            progress("steps",n,d)
    finally:
        b.close()


def run_all(workers):
    from concurrent.futures import ThreadPoolExecutor
    jobs = [("transient",3200), ("transient",800), ("transient",50)]
    jobs += [("held",FIELD_RATIO,*FIELDS[i:i+3]) for i in range(0,len(FIELDS),3)]
    jobs += [("held",r,0,80) for r in RATIOS if r != FIELD_RATIO]
    logs=OUT/"logs"
    logs.mkdir(parents=True,exist_ok=True)

    def execute(job):
        path = logs/("_".join(map(str,job))+".log")
        progress("start",job)
        with path.open("a",encoding="utf-8") as log:
            result = subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),*map(str,job)],
                                    stdout=log,stderr=subprocess.STDOUT)
        progress("finish",job,result.returncode)
        return result.returncode

    def launch(job):
        from run_checkpoint import run_unit
        paths = []
        if job[0] == "transient":
            tr = job[1]
            paths = [f"fixed_m/{name}_{tr}_dt1.txt" for name in ("ramp", "fixed_m")]
            paths.extend(f"fixed_m/shape_{tr}_{t}.npz" for t in (0, 800))
            if tr == FIGURE_RISE_TIMES[0]:
                paths.append("fixed_m/bias.npz")
        else:
            paths = [f"cases/r{job[1]:g}/h{field}" for field in job[2:]]
        return run_unit(OUT, "_".join(map(str, job)), paths, lambda: execute(job))

    metadata(OUT/"run.json",mesh=MESH,ratios=RATIOS,field_ratio=FIELD_RATIO,fields_mT=FIELDS,
             dt_ps=1.,steps=800,rise_ps=FIGURE_RISE_TIMES,hold_ps=loading_rate.HOLD,workers=workers,
             source_hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in
             ("held_field.py","thin_field.py","loading_rate.py","bending_surface.py","check_loading_rate.py")})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        errors=[j for j,rc in zip(jobs,pool.map(launch,jobs)) if rc]
    if errors:
        raise RuntimeError(f"Failures: {errors}")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job",choices=["probe","held","transient","all"])
    ap.add_argument("value",type=float)
    ap.add_argument("fields",nargs="*",type=int)
    args=ap.parse_args()
    if args.job=="all":
        if args.value < 1 or not args.value.is_integer():
            ap.error("Use a positive integer worker count")
        run_all(int(args.value))
    elif args.job=="probe":
        probe(args.value)
    elif args.job=="held":
        assert args.value in RATIOS
        held(args.value,args.fields or (FIELDS if args.value==FIELD_RATIO else (0,80)))
    else:
        assert args.value in FIGURE_RISE_TIMES
        transient(int(args.value))
