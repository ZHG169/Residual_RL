"""Test 37: where pi_H (9 starts) and seed 6 (5 starts) get stuck, block roll and contacts.

    PYTHONPATH=. .venv/bin/python scripts/jam_contacts.py
"""
import json,numpy as np,pandas as pd
from pathlib import Path
from stable_baselines3 import TD3
from residual_rl.make_env import hand_kwargs, make_env
d=pd.read_csv("runs/diagnostics/paired_starts_test37.csv")
def go(seed,starts):
    r=Path(f"runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0/residual/seed_{max(seed,0)}");c=json.loads((r/"config.json").read_text())
    env=make_env(residual=True,tilt_penalty=c["tilt_penalty"],hand_max_speed=c["hand_max_speed"],robot=c["robot"],scene=c["scene"],**hand_kwargs(c));e=env.unwrapped
    m=TD3.load(r/"checkpoints/model_200000_steps.zip",device="cpu")
    for s in starts:
        o,_=env.reset(seed=int(s))
        x0=1000*(e.ee_pos()-e.goal)
        for t in range(100): o,_,_,_,i=env.step(np.zeros(3,np.float32) if seed<0 else m.predict(o,deterministic=True)[0])
        R=e.data.body("held_block").xmat.reshape(3,3); p=1000*(e.ee_pos()-e.goal)
        pairs=set()
        for k in range(e.data.ncon):
            g=[e.model.geom(q).name for q in (e.data.contact[k].geom1,e.data.contact[k].geom2)]
            if "held_block" in g: pairs.add([x for x in g if x!="held_block"][0] if set(g)!={"held_block"} else "")
        print(seed,s,i["is_success"],"start",x0[:2].round(1),"end",p.round(2),"roll about y %.2f deg"%np.degrees(np.arctan2(R[0,2],R[2,2])),"bottom-right corner x %.1f"%(p[0]+1000*(R@[0.0143,0,-0.04])[0]),pairs)
go(-1,d[(d.seed==-1)&(d.success==0)].start)
f=d[(d.seed==6)&(d.step==200000)&(d.success==0)]; go(6,f.start)
