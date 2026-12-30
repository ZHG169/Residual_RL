"""Does min(Q1, Q2) hold back the positive Q values?  Target critics at the policy's own states and smoothed target actions.

    PYTHONPATH=.:scripts uv run python scripts/twin_q.py --runs runs/tune/<tag>/rot_0.0/residual

True Q is <= 0 (reward <= 0).  "one" = exactly one critic positive (min fixes it), "both" = both positive (min cannot).
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env


def job(args):
    run, step, episodes = args
    torch.set_num_threads(1)
    torch.manual_seed(0)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    O = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=80_000 + ep)
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            O.append(obs.copy())
            done = term or trunc
    with torch.no_grad():
        o = torch.as_tensor(np.array(O), dtype=torch.float32)
        a = model.actor_target(o)
        a = (a + (torch.randn_like(a) * cfg["target_noise"]).clamp(-cfg["target_noise_clip"], cfg["target_noise_clip"])).clamp(-1, 1)
        q1, q2 = (q.numpy()[:, 0] for q in model.critic_target(o, a))
    p1, p2 = q1 > 0, q2 > 0
    return dict(seed=run.name, step=step, q1=q1.mean(), q2=q2.mean(), min=np.minimum(q1, q2).mean(), gap=np.abs(q1 - q2).mean(),
                one=(p1 ^ p2).mean(), both=(p1 & p2).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[50_000, 100_000, 120_000, 150_000, 200_000, 300_000, 500_000])
    p.add_argument("--episodes", type=int, default=10)
    a = p.parse_args()
    with Pool(24) as pool:
        df = pd.DataFrame(pool.map(job, [(r, s, a.episodes) for r in sorted(Path(a.runs).glob("seed_*")) for s in a.steps], chunksize=1))
    g = df.drop(columns="seed").groupby("step")
    print("median over seeds\n" + g[["q1", "q2", "min", "gap"]].median().round(2).to_string())
    print("mean share of states\n" + g[["one", "both"]].mean().round(3).to_string())
    print(df.pivot(index="seed", columns="step", values="both").round(2).to_string())
    print(df[df.step == max(a.steps)].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
