"""Test 32 seed 7: one-step and multi-step deviations from the jammed state (step 50 on), vs the critic.

    MUJOCO_GL=egl PYTHONPATH=.:scripts .venv/bin/python scripts/jam_escape.py
"""
import json, itertools, numpy as np, torch, sys
from multiprocessing import Pool
from pathlib import Path
from stable_baselines3 import TD3
from residual_rl.make_env import hand_kwargs, make_env
from residual_rl.envs.block_insert import POS_SCALE
D=Path("runs/tune/sawyer_v5_r0_gap1_n0_lam0.3_500k/rot_0.0/residual/seed_7"); T=50; G=.99
def mk(step):
    torch.set_num_threads(1); c=json.loads((D/"config.json").read_text())
    e=make_env(residual=True,block_rotation_range=0.0,tilt_penalty=c["tilt_penalty"],robot=c["robot"],scene=c["scene"],hand_max_speed=c["hand_max_speed"],**hand_kwargs(c))
    return e,TD3.load(D/"checkpoints"/f"model_{step}_steps.zip",device="cpu")
def ro(e,m,seed,f=None):
    o,_=e.reset(seed=seed);O=[];U=[];R=[]
    for t in range(100):
        u=m.predict(o,deterministic=True)[0]
        if f is not None and t>=T: u=f(t-T,o,u)
        O.append(o);U.append(u);o,r,a,b,i=e.step(np.asarray(u,np.float32));R.append(r)
    return np.array(O),np.array(U),np.array(R),float(i["is_success"])
def job(j):
    step,seed=j; e,m=mk(step); O,U,R,ok=ro(e,m,seed); s=O[T]; g=G**np.arange(100-T)
    hand=lambda o:e.controller(o)
    q=lambda a:m.critic.q1_forward(torch.as_tensor(s)[None],torch.as_tensor(np.asarray(a,np.float32))[None]).item()
    out={"step":step,"seed":seed,"ok":ok,"traj":[(t,(O[t][9:12]*POS_SCALE*100).round(2).tolist(),O[t][3:6].round(2).tolist(),hand(O[t]).round(2).tolist(),U[t].round(2).tolist()) for t in (0,10,20,30,50,70,99)]}
    grid=list(itertools.product((-1,0,1),repeat=3))
    with torch.no_grad(): Q={a:q(a) for a in grid}; Qs=q(U[T])
    one={a:(lambda r:((g*r[2][T:]).sum(),r[3]))(ro(e,m,seed,lambda k,o,u,a=a:np.array(a) if k==0 else u)) for a in grid}
    sg=lambda v:-np.sign(v)
    def lift(n):
        def f(k,o,u):
            if k<n: return np.array([0,0,1.])
            return np.zeros(3)
        return f
    def slide(k,o,u): x=o[9:12]*POS_SCALE*100; return np.array([np.clip(-x[0],-1,1),np.clip(-x[1],-1,1),0])
    def liftslide(k,o,u):
        a=slide(k,o,u)
        if k<8: a[2]=1.
        return a if k<12 else np.zeros(3)
    pol={"stay":None,"zero":lambda k,o,u:np.zeros(3),"lift5":lift(5),"lift10":lift(10),"slide":slide,"lift+slide":liftslide}
    P={n:(lambda r:((g*r[2][T:]).sum(),r[3]))(ro(e,m,seed,f)) for n,f in pol.items()}
    out.update(Q=Q,Qs=Qs,one=one,P=P); return out
if __name__=="__main__":
    J=[(k,50000+i) for k in (380000,400000,450000,500000) for i in range(10)]
    with Pool(10) as p: res=p.map(job,J,chunksize=1)
    for k in (380000,400000,450000,500000):
        r=[x for x in res if x["step"]==k]; print("\n###",k,"ok",[x["ok"] for x in r])
        for t in r[0]["traj"]: print("  t,pos cm,F,piH,u",t)
        print(" Q(policy) %.2f  Qgrid min %.2f max %.2f"%(np.mean([x["Qs"] for x in r]),np.mean([min(x["Q"].values()) for x in r]),np.mean([max(x["Q"].values()) for x in r])), "argmax",[max(x["Q"],key=x["Q"].get) for x in r])
        print(" one-step dev: best true",np.mean([max(v[0] for v in x["one"].values()) for x in r]).round(2),"stay",np.mean([x["P"]["stay"][0] for x in r]).round(2),"success frac over all dev",np.mean([v[1] for x in r for v in x["one"].values()]).round(3))
        for n in r[0]["P"]: print("  ",n,"ret %.2f ok %.1f"%(np.mean([x["P"][n][0] for x in r]),np.mean([x["P"][n][1] for x in r])))
