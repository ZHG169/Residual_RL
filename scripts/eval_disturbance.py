import json,sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np,pandas as pd,torch
from stable_baselines3 import TD3
from residual_rl.make_env import hand_kwargs, make_env
# usage: eval_disturbance.py OUT.csv [RUN_DIR] [STEPS,comma,separated]   (defaults: short test 10)
R=Path(sys.argv[2] if len(sys.argv)>2 else "runs/tune/sawyer_v2_r0_l2_1.0_lr3e-4_v0.5_rinit/rot_0.0")
STEPS=[int(x) for x in sys.argv[3].split(",")] if len(sys.argv)>3 else [10000,20000,50000,100000,200000]
def run(j):
    m,s,step=j;torch.set_num_threads(1)
    d=R/("residual" if m=="pi_H" else m)/f"seed_{s}";c=json.loads((d/"config.json").read_text())
    env=make_env(residual=m!="rl",block_rotation_range=0.,tilt_penalty=c["tilt_penalty"],hand_max_speed=c["hand_max_speed"],robot=c["robot"],scene=c["scene"],**hand_kwargs(c))
    if m!="pi_H":
        ck=[p for p in (d/"checkpoints").glob("*.zip") if int(p.stem.split("_")[1])==step][0];mod=TD3.load(ck,device="cpu")
    out=[]
    for ep in range(30):
        o,_=env.reset(seed=50000+ep);done=False;I=[]
        while not done:
            a=np.zeros(3,np.float32) if m=="pi_H" else mod.predict(o,deterministic=True)[0]
            o,_,te,tr,i=env.step(a);done=te or tr
            I.append((max(abs(i["tilt_left"]),abs(i["tilt_right"])),max(i["move_left"],i["move_right"]),i["dist"]))
        I=np.array(I);out.append((m,s,step,i["is_success"],np.degrees(I[:,0].max()),np.degrees(I[-1,0]),I[:,1].max()*1e3,I[-1,1]*1e3,I[-1,2]*1e3,int((I[:,2]<.01).argmax())))
    return out
if __name__=="__main__":
    J=[("pi_H",0,0)]+[(m,s,t) for m in("residual","rl") for s in range(10) for t in STEPS]
    with Pool(24) as p:D=sum(p.map(run,J,chunksize=1),[])
    D=pd.DataFrame(D,columns="m seed step succ peak_tilt end_tilt peak_mv end_mv dist t_in".split());D.to_csv(sys.argv[1],index=False)
    pd.set_option("display.width",200)
    print(D.groupby(["m","step"]).mean(numeric_only=True).drop(columns="seed").round(2))
    print(D[D.succ].groupby(["m","step"])[["peak_tilt","peak_mv"]].quantile([.5,.95,1]).unstack().round(2))
    for mv,ti in((20,99),(10,5.7),(5,5.7),(3,3),(2,2),(1,1)):
        D["s"]=D.succ&(D.peak_mv<mv)&(D.peak_tilt<ti);print(mv,"mm",ti,"deg",D.groupby(["m","step"]).s.mean().round(2).to_dict())
    print(D[D.step==STEPS[-1]].groupby(["m","seed"])[["peak_tilt","peak_mv","end_mv"]].mean().round(2))
