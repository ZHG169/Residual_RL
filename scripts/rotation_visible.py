"""Is the initial block rotation visible in the observation, and how does the accurate pi_H fail at r = 0.3?  (300 episodes)

    PYTHONPATH=.:scripts uv run python scripts/rotation_visible.py
"""
import numpy as np, mujoco
from residual_rl.make_env import make_env
from residual_rl.envs.block_insert import POS_SCALE
env=make_env(residual=True,block_rotation_range=0.3,tilt_penalty=.3,hand_max_speed=.5,robot="sawyer",scene="v2");e=env.unwrapped
rows=[]
for s in range(300):
    o,_=env.reset(seed=50000+s)
    yaw=[]
    for b in("left_block","right_block"):
        m=e.data.body(b).xmat.reshape(3,3);yaw.append(np.arctan2(m[1,0],m[0,0]))
    up=[e.data.body(b).xmat.reshape(3,3)[2,2] for b in("left_block","right_block")]
    o0=o.copy()
    for t in range(100):o,r,_,_,i=env.step(np.zeros(3))
    zf=(o[11]*POS_SCALE*1000)
    rows.append([*yaw,*(o0[12:18]*POS_SCALE*1000),i["is_success"],max(abs(i["tilt_left"]),abs(i["tilt_right"]))>.1,zf,*up])
R=np.array(rows,float)
print("yaw range",R[:,0].min(),R[:,0].max(),"upright min",R[:,-2:].min())
print("initial block-position inputs sd [mm]",R[:,2:8].std(0).round(4),"mean",R[:,2:8].mean(0).round(2))
print("corr yaw_left/right with inputs");print(np.round([[np.corrcoef(R[:,a],R[:,b])[0,1] if R[:,b].std()>1e-6 else 0 for b in range(2,8)] for a in(0,1)],2))
ok=R[:,8]>0;print("success",ok.mean(),"tilted",R[:,9].mean(),"stuck above >30mm not tilted",((~ok)&(R[:,9]==0)&(R[:,10]>30)).mean())
m=np.abs(R[:,:2]).max(1)
for a,b in((0,.1),(.1,.2),(.2,.3)):k=(m>=a)&(m<b);print(f"larger |yaw| {a}-{b}: n={k.sum()} success={ok[k].mean():.2f}")
