"""How do the policies (300K, or STEP=...) fail, and do the standing blocks move?  60 new episodes per seed.

    PYTHONPATH=.:scripts uv run python scripts/fail_kinds.py nocap_l2_1.0_qclip nocap_l2_1.0_qclip_cm
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from y_signal import build
from z_blame import load, mm
STEP = int(os.environ.get("STEP", 300_000))  # checkpoint to load
def job(a):
    run,pih=a; _,env=build(run); m=load(run,STEP); out=[]
    for ep in range(60):
        o,_=env.reset(seed=140000+ep); off=env.controller._offset*1000; us=[]; tx=[]; ty=[]
        for t in range(100):
            u=np.zeros(3) if pih else m.predict(o,deterministic=True)[0]; us.append(u); q=mm(o)
            if abs(q[0])>3: tx.append(-u[0]*np.sign(q[0]))
            if abs(q[1])>3: ty.append(-u[1]*np.sign(q[1]))
            o,r,*_,i=env.step(u)
        p=mm(o); mv=max(i["move_left"],i["move_right"])*1000
        out.append(dict(who="pi_H" if pih else run.parents[2].name.split("badpih12_")[1],ok=i["is_success"],x=abs(p[0]),y=abs(p[1]),z=p[2],dist=i["dist"]*1000,move=mv,tilt=max(abs(i["tilt_left"]),abs(i["tilt_right"])),offx=abs(off[0]),offy=abs(off[1]),ux=abs(np.mean([u[0] for u in us[-20:]])),uy=abs(np.mean([u[1] for u in us[-20:]])),ty=np.mean(ty),tx=np.mean(tx),umax=np.mean(np.abs(us)>.95)))
    return out
R="runs/tune/sawyer_v2_r0_badpih12_%s/rot_0.0/residual"
runs=[(r,False) for t in (sys.argv[1:] or ["nocap_l2_1.0_qclip","nocap_nol2_qclip"]) for r in sorted(Path(R%t).glob("seed_*"))]
runs.append((runs[0][0],True))
with Pool(21) as p: d=pd.DataFrame(sum(p.map(job,runs,chunksize=1),[]))
d["kind"]=np.where(d.ok,"ok",np.where(d.tilt>.1,"tilt",np.where(d.z>10,"stuck above",np.where(d.dist>=10,"inserted, off >1cm","moved"))))
pd.set_option("display.width",200)
print(d.groupby("who").kind.value_counts(normalize=True).unstack().round(3).to_string())
print(d.groupby(["who","kind"])[["x","y","z","dist","move","offx","offy","ux","uy"]].median().round(2).to_string())
d["moved2mm"]=d.move>2; print(d.groupby(["who"]).moved2mm.mean(), d[d.ok].groupby("who").moved2mm.mean())
print("mean residual towards the visible goal (|error| > 3 mm, + = right way), share of saturated components")
print(d.groupby("who")[["tx","ty","umax"]].mean().round(3).to_string())
