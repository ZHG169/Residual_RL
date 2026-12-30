"""Early checkpoints: does the critic rank one-step action changes like the simulator does, and do force spikes matter?

    PYTHONPATH=.:scripts uv run python scripts/probe_critic_early.py runs/tune/<tag>/rot_0.0/residual
sign_ok: share of random one-step changes where the critic gets the direction right (0.5 = coin flip).
"""

import json,sys,numpy as np,pandas as pd,torch
from multiprocessing import Pool
from pathlib import Path
from stable_baselines3 import TD3
from residual_rl.make_env import make_env,hand_kwargs
D=Path(sys.argv[1]); G=.99
def job(a):
    s,st=a; torch.set_num_threads(1); c=json.loads((D/f"seed_{s}/config.json").read_text())
    env=make_env(residual=True,block_rotation_range=0.0,tilt_penalty=c["tilt_penalty"],hand_max_speed=c["hand_max_speed"],robot=c["robot"],scene=c["scene"],**hand_kwargs(c))
    M=TD3.load(D/f"seed_{s}/checkpoints/model_{st}_steps.zip",device="cpu"); mu=lambda o:M.predict(o,deterministic=True)[0]
    q=lambda o,u:M.critic.q1_forward(torch.as_tensor(np.atleast_2d(o)),torch.as_tensor(np.atleast_2d(u))).detach().numpy().ravel()
    def play(ep,f,n0=None,o0=None):
        o,_=env.reset(seed=50000+ep);done=False;O=[];U=[];R=[];t=0
        while not done:
            u=mu(f(o))
            if t==n0: u=u+o0
            u=np.clip(u,-1,1).astype(np.float32); O.append(o);U.append(u);o,r,a_,b,i=env.step(u);R.append(r);done=a_ or b;t+=1
        return np.array(O),np.array(U),np.array(R),i
    def nof(o): o=o.copy();o[3:9]=0;return o
    def clip(o): o=o.copy();o[3:9]=np.clip(o[3:9],-1,1);return o
    out=dict(seed=s,step=st)
    base=[play(e,lambda o:o) for e in range(25)]
    O=np.concatenate([b[0] for b in base]);U=np.concatenate([b[1] for b in base]);f=np.abs(O[:,3:9]).max(1)
    out["succ"]=np.mean([b[3]["is_success"] for b in base]); out["succ_noF"]=np.mean([play(e,nof)[3]["is_success"] for e in range(25)]); out["succ_clipF"]=np.mean([play(e,clip)[3]["is_success"] for e in range(25)])
    out["f>1"]=(f>1).mean(); out["f>10"]=(f>10).mean(); out["fmax"]=f.max()
    big=f>10
    if big.any():
        d=mu(O[big])-mu(np.array([nof(o) for o in O[big]])); out["du_spike"]=np.abs(d).mean()
        out["dQ_spike"]=np.abs(q(O[big],U[big])-q(np.array([nof(o) for o in O[big]]),U[big])).mean()
    # one-step perturbations: does the critic rank actions correctly?
    rng=np.random.default_rng(0);T=[];C=[]
    for e in range(12):
        b=base[e]; t0=int(rng.integers(5,60)); g0=(G**np.arange(100-t0)*b[2][t0:]).sum()
        for _ in range(4):
            d=rng.normal(0,.5,3); p=play(e,lambda o:o,t0,d); T.append((G**np.arange(100-t0)*p[2][t0:]).sum()-g0); C.append(q(b[0][t0],p[1][t0])[0]-q(b[0][t0],b[1][t0])[0])
    T=np.array(T);C=np.array(C);k=np.abs(T)>.002
    out["sign_ok"]=(np.sign(T)==np.sign(C))[k].mean(); out["rank_corr"]=pd.Series(T).rank().corr(pd.Series(C).rank()); out["true_mag"]=np.median(np.abs(T)); out["critic_mag"]=np.median(np.abs(C))
    return out
if __name__=="__main__":
    with Pool(30) as p: d=pd.DataFrame(p.map(job,[(s,t) for t in(10000,30000,50000,100000) for s in range(10)],chunksize=1))
    print(d.groupby("step").mean().drop(columns="seed").round(3).T.to_string())
