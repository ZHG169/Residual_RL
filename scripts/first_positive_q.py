"""Where does Q turn positive first?  States visited with exploration noise (stand-in for the replay buffer), every 10K steps.

    PYTHONPATH=.:scripts uv run python scripts/first_positive_q.py --runs runs/tune/<tag>/rot_0.0/residual

For the first checkpoint of a seed where more than 0.5 % of the states have min(Q1, Q2) > 0: how do those states differ from the rest?
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import POS_SCALE
from residual_rl.make_env import hand_kwargs, make_env


def job(args):
    run, step, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    m = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    rng = np.random.default_rng(step)
    S, U, R, X = [], [], [], []
    for ep in range(episodes):
        o, _ = env.reset(seed=100_000 + ep)
        b0, sig = o[12:18].copy(), cfg["expl_noise_mix"][ep % len(cfg["expl_noise_mix"])]
        for t in range(100):
            u = np.clip(m.predict(o, deterministic=True)[0] + rng.normal(0, sig, 3), -1, 1).astype(np.float32)
            S.append(o), U.append(u)
            moved = np.abs((o[12:18] - b0).reshape(2, 3)).max() * POS_SCALE * 100
            o, r, *_, info = env.step(u)
            R.append(r)
            X.append([t, moved, max(abs(info["tilt_left"]), abs(info["tilt_right"])), np.linalg.norm(S[-1][9:11]) * POS_SCALE * 100,
                      S[-1][11] * POS_SCALE * 100, np.abs(S[-1][3:6]).max(), np.linalg.norm(S[-1][9:11] - S[-1][0:2]) * POS_SCALE * 100])
    with torch.no_grad():
        q = torch.min(*m.critic(torch.as_tensor(np.array(S), dtype=torch.float32), torch.as_tensor(np.array(U)))).numpy()[:, 0]
    d = pd.DataFrame(X, columns=["t", "block_moved_cm", "tilt", "held_xy_cm", "held_z_cm", "force", "slip_cm"])
    return run.name, step, d.assign(q=q, r=R)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=list(range(10_000, 260_000, 10_000)))
    p.add_argument("--episodes", type=int, default=30)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    with Pool(28) as pool:
        res = pool.map(job, [(r, s, a.episodes) for r in runs for s in a.steps], chunksize=1)
    share = pd.DataFrame([dict(seed=n, step=s // 1000, pos=(d.q > 0).mean()) for n, s, d in res])
    print("share of states with Q > 0 (columns: K steps)\n" + share.pivot(index="seed", columns="step", values="pos").round(2).to_string())
    print("\nfirst checkpoint with > 0.5 % positive: medians of positive vs other states")
    rows = []
    for r in runs:
        for n, s, d in res:
            if n == r.name and (d.q > 0).mean() > 0.005:
                for k, g in d.groupby(d.q > 0):
                    rows.append(dict(seed=n, step=s, positive=k, n=len(g), **g.drop(columns="t").median(), qmax=g.q.max(), toppled=(g.tilt > 0.5).mean(), t=g.t.median()))
                break
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
