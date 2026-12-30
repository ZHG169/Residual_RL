"""Residual seed 6 jammed at step 40 (start 50001): one step with residual z changed, effect on contact force and reward."""
import json, copy, numpy as np, torch
from pathlib import Path
from stable_baselines3 import TD3
from residual_rl.make_env import hand_kwargs, make_env
from residual_rl.envs.block_insert import FORCE_SCALE
R = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0/residual/seed_6")
c = json.loads((R / "config.json").read_text()); m = TD3.load(R / "model.zip", device="cpu")
def mk(): return make_env(residual=True, block_rotation_range=0.0, tilt_penalty=.1, robot="sawyer", scene="v5", hand_max_speed=.5, **hand_kwargs(c))
def to_jam(env):
    o, _ = env.reset(seed=50001)
    for t in range(40): o, *_ = env.step(m.predict(o, deterministic=True)[0])
    return o
for dz in (-0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 0.6, 1.0):
    env = mk(); o = to_jam(env); e = env.unwrapped
    u = m.predict(o, deterministic=True)[0].copy(); u[2] += dz
    o2, r, *_ = env.step(u.astype(np.float32))
    z = (e.ee_pos() - e._goal)[2] * 1000
    print(f"residual z {u[2]:+.2f} (policy {u[2]-dz:+.2f}, +{dz:.1f}): next-step Fz {o2[5]*FORCE_SCALE:6.1f} N  held z {z:6.2f} mm  reward {r:.4f}")
