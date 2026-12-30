"""No training: act with argmax_a Q(s,a) - c*mean(a^2) from the trained critic (test 14, 500K), for several c.

    PYTHONPATH=.:scripts uv run python scripts/check_l2.py
"""
import json, itertools, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from pathlib import Path
from stable_baselines3 import TD3
from residual_rl.make_env import hand_kwargs, make_env
R=Path("runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/residual")
G=torch.tensor(list(itertools.product(np.linspace(-1,1,9),repeat=3)),dtype=torch.float32)
def run(job):
    s,mode=job; torch.set_num_threads(1); d=R/f"seed_{s}"; c=json.loads((d/"config.json").read_text())
    env=make_env(residual=True,block_rotation_range=0.0,tilt_penalty=c["tilt_penalty"],hand_max_speed=c["hand_max_speed"],robot=c["robot"],scene=c["scene"],**hand_kwargs(c))
    m=TD3.load(d/"model.zip",device="cpu"); out=[]
    for ep in range(50):
        o,_=env.reset(seed=50000+ep); off=env.controller._offset.copy(); done=False; A=[]; gr=[]
        while not done:
            if mode=="actor": a=m.predict(o,deterministic=True)[0]
            elif mode=="pi_H": a=np.zeros(3,np.float32)
            else:
                with torch.no_grad():
                    q=m.critic.q1_forward(torch.as_tensor(o)[None].expand(len(G),-1),G)[:,0]-mode*G.pow(2).mean(1)
                a=G[q.argmax()].numpy()
            if mode=="actor":
                u=torch.as_tensor(a)[None].clone().requires_grad_(); m.critic.q1_forward(torch.as_tensor(o)[None],u).sum().backward(); gr.append(u.grad[0].numpy())
            A.append(a); o,_,t,tr,i=env.step(a); done=t or tr
        h=np.asarray(o)[9:12]
        from residual_rl.envs.block_insert import POS_SCALE
        p=h*POS_SCALE*1000; A=np.array(A[-30:]); g=np.array(gr[-30:]).mean(0) if gr else [np.nan]*3
        out.append((str(mode),s,ep,i["is_success"],i["dist"]*1000,off[0]*1000,off[1]*1000,*p,*A.mean(0),*g,max(i.get("tilt_left",0),i.get("tilt_right",0))))
    return out
if __name__=="__main__":
    jobs=[(s,m) for m in ("pi_H","actor",1.0,0.1,0.01,0.0) for s in range(10)]
    with Pool(24) as p: r=sum(p.map(run,jobs,chunksize=1),[])
    d=pd.DataFrame(r,columns="mode seed ep ok dist ox oy px py pz ax ay az gx gy gz tilt".split()); d.to_csv("runs/diagnostics/l2check_sawyer_v2_r0_badpih12_res0.3_500k.csv",index=False)
    d["corr_y"]=1-d.py/d.oy
    print(d.groupby("mode").agg(ok=("ok","mean"),dist=("dist","median"),abs_oy=("oy",lambda x:x.abs().mean()),abs_py=("py",lambda x:x.abs().mean()),abs_px=("px",lambda x:x.abs().mean()),pz=("pz","median"),corr=("corr_y","median"),tilt=("tilt","max")).round(3))
    print(d.groupby(["mode","seed"]).ok.mean().unstack().round(2))
    a=d[d["mode"]=="actor"].copy(); s=np.sign(a.oy); a["push"]=-a.ay*s; a["grad"]=-a.gy*s
    a["bin"]=pd.cut(a.oy.abs(),[0,3,6,9,12]); print(a.groupby("bin",observed=True)[["ok","push","grad","py"]].agg({"ok":"mean","push":"mean","grad":"mean","py":lambda x:x.abs().mean()}).round(4))
