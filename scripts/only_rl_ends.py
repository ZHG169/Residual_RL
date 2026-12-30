"""How do the Only RL policies of test 26 end?  60 episodes per seed at 300K, 400K and 500K.

    PYTHONPATH=.:scripts uv run python scripts/only_rl_ends.py
"""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from z_blame import load, mm
from residual_rl.make_env import hand_kwargs, make_env
R=Path("runs/tune/sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_500k_rl/rot_0.0/rl")
def job(a):
    s,st=a; run=R/f"seed_{s}"; cfg=json.loads((run/"config.json").read_text())
    env=make_env(residual=False,block_rotation_range=cfg["block_rotation"],tilt_penalty=cfg["tilt_penalty"],hand_max_speed=cfg["hand_max_speed"],robot=cfg["robot"],scene=cfg["scene"],**hand_kwargs(cfg))
    m=load(run,st); out=[]
    for ep in range(60):
        o,_=env.reset(seed=140000+ep); U=[]
        for t in range(100):
            u=m.predict(o,deterministic=True)[0]; U.append(u); o,r,*_,i=env.step(u)
        p=mm(o); U=np.array(U)
        out.append(dict(step=st,seed=s,ok=i["is_success"],dist=i["dist"]*1000,x=p[0],y=p[1],z=p[2],tilt=max(abs(i["tilt_left"]),abs(i["tilt_right"])),move=max(i["move_left"],i["move_right"])*1000,uabs=np.abs(U).mean()))
    return out
if __name__=="__main__":
    with Pool(20) as p: d=pd.DataFrame(sum(p.map(job,[(s,st) for st in(300000,400000,500000) for s in range(10)],chunksize=1),[]))
    d["kind"]=np.where(d.ok,"ok",np.where(d.tilt>.1,"tilt",np.where(d.z>10,"stuck above",np.where(d.dist>=10,"inserted, off >1cm","moved"))))
    print(d.groupby("step").kind.value_counts(normalize=True).unstack().round(3).to_string())
    print(d.groupby(["step","seed"])[["ok","dist","x","y","z","move","uabs"]].agg("median").join(d.groupby(["step","seed"]).ok.mean().rename("rate")).round(2).drop(columns="ok").to_string())
    print("within-seed spread of final y (sd, mm)",d.groupby(["step","seed"]).y.std().median().round(2))
    print("near miss: not ok, z<10, tilt ok, 10<dist<20mm",((~d.ok.astype(bool))&(d.z<10)&(d.tilt<.1)&d.dist.between(10,20)).groupby(d.step).mean().round(3).to_dict())
    e=d[d.step==500000].groupby("seed").ok.mean().values; print("500K",e.mean().round(3),np.percentile(np.random.default_rng(0).choice(e,(10000,10)).mean(1),[2.5,97.5]).round(3))
