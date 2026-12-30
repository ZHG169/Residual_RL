"""Test 26: is Only RL held back by the action L2 or by the critic?  One-step push toward the goal, true vs Q1 slope, per axis.

    PYTHONPATH=.:scripts uv run python scripts/only_rl_l2.py
"""
from multiprocessing import Pool
import json,numpy as np,pandas as pd,torch,sys
from pathlib import Path
from z_blame import load,mm
from residual_rl.make_env import hand_kwargs,make_env
R=Path("runs/tune/sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_500k_rl/rot_0.0/rl");G=.99;D=.3
def job(a):
    s,st,ep=a;run=R/f"seed_{s}";c=json.loads((run/"config.json").read_text())
    env=make_env(residual=False,block_rotation_range=c["block_rotation"],tilt_penalty=c["tilt_penalty"],hand_max_speed=c["hand_max_speed"],robot=c["robot"],scene=c["scene"],**hand_kwargs(c))
    m=load(run,st);mu=lambda o:m.predict(o,deterministic=True)[0]
    def rep(t0):
        o,_=env.reset(seed=160000+ep)
        for _ in range(t0):o,*_=env.step(mu(o))
        return o
    out=[]
    for t0 in(3,10,20,40,80):
        s0=rep(t0);p=mm(s0);u0=mu(s0)
        def ret(hold,d,i):
            o=rep(t0);g=0
            for t in range(100):
                u=mu(o).copy()
                if t<hold:u[i]=d
                o,r,*_=env.step(u);g+=G**t*r
            return g+G**100*r/(1-G)
        for i,ax in enumerate("xyz"):
            if abs(p[i])<3:continue
            sg=-np.sign(p[i]);U=[]
            for d in(D,-D):
                u=u0.copy();u[i]=d*sg;U.append(u)
            with torch.no_grad():q=m.critic.q1_forward(torch.as_tensor(np.stack([s0,s0])),torch.as_tensor(np.stack(U),dtype=torch.float32)).numpy().ravel()
            tr=(ret(1,D*sg,i)-ret(1,-D*sg,i))/(2*D);t10=ret(10,D*sg,i)-ret(10,0.,i)
            out.append(dict(step=st,seed=s,t=t0,ax=ax,err=abs(p[i]),u=u0[i]*sg,true=tr,critic=(q[0]-q[1])/(2*D),push10=t10))
    return out
if __name__=="__main__":
    with Pool(20) as P:d=pd.DataFrame(sum(P.imap_unordered(job,[(s,st,e) for st in(300000,500000) for s in range(10) for e in range(6)]),[]))
    d["phase"]=np.where(d.t<40,"moving (t<40)","stopped (t>=40)")
    f=lambda x:pd.Series(dict(n=len(x),err=x.err.median(),u=x.u.median(),true=x.true.median(),critic=x.critic.median(),tr_pos=(x.true>0).mean(),cr_pos=(x.critic>0).mean(),u_L2_true=1.5*x.true.median(),u_L2_critic=1.5*x.critic.median(),push10=x.push10.median(),push10_pos=(x.push10>0).mean()))
    pd.set_option("display.width",220)
    print(d.groupby(["step","ax","phase"]).apply(f,include_groups=False).round(3).to_string())
    print(d[(d.t>=40)&(d.step==500000)].groupby(["seed","ax"]).apply(f,include_groups=False).round(3).to_string())
