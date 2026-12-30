"""Test 37: size of pi_H vs the learned residual pi_theta, step by step, on the deterministic policy.

Run from repro/ with PYTHONPATH=.:scripts. Units: normalized action, 1 = 1 cm/step.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env
from residual_rl.wrappers import ResidualWrapper

R = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0/residual")
STEPS = [0, 10_000, 50_000, 100_000, 150_000, 200_000]
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 30
FIRST = 50_000  # same evaluation starts as eval_checkpoints.py


def run(job):
    seed, step = job
    torch.set_num_threads(1)
    cfg = json.loads((R / f"seed_{seed}/config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    w = env
    while not isinstance(w, ResidualWrapper):
        w = w.env
    model = TD3.load(R / f"seed_{seed}/checkpoints/model_{step}_steps.zip", device="cpu")
    rows = []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=FIRST + ep)
        done, t = False, 0
        while not done:
            th = model.predict(obs, deterministic=True)[0]
            h = w.controller(w._obs)
            obs, r, term, trunc, info = env.step(th)
            rows.append(dict(seed=seed, step=step, ep=ep, t=t, hx=h[0], hy=h[1], hz=h[2], tx=th[0], ty=th[1], tz=th[2],
                             success=float(info["is_success"]) if (term or trunc) else np.nan))
            done, t = term or trunc, t + 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    jobs = [(s, k) for s in range(10) for k in STEPS]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 30) as p:
        df = pd.concat(p.map(run, jobs, chunksize=1))
    df.to_parquet(sys.argv[1]) if sys.argv[1].endswith(".parquet") else df.to_csv(sys.argv[1], index=False)
    print("saved", sys.argv[1], len(df))
