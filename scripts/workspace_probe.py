"""Is the +-10 cm workspace too small?  Same policies, same episodes, only the x / y limit changes (evaluation only, no training).

    PYTHONPATH=.:scripts uv run python scripts/workspace_probe.py --runs runs/tune/<tag>/rot_0.0/residual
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
    run, step, lim, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    base = env.unwrapped
    goal_xy = (base.workspace_low[:2] + base.workspace_high[:2]) / 2
    base.workspace_low[:2], base.workspace_high[:2] = goal_xy - lim, goal_xy + lim
    m = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu") if step else None
    out = []
    for ep in range(episodes):
        o, _ = env.reset(seed=110_000 + ep)
        far, ret = [], 0.0
        for _ in range(100):
            o, r, *_, info = env.step(m.predict(o, deterministic=True)[0] if step else np.zeros(3, np.float32))
            far.append(np.abs(o[9:11]).max() * POS_SCALE)
            ret += r
        far = np.array(far)
        out.append([info["is_success"], ret, far.max() * 100, far[-1] * 100, (far > lim - 0.01).mean()])
    return dict(seed=run.name, step=step, limit_cm=lim * 100, **dict(zip(["success", "ret", "farthest_cm", "end_cm", "at_edge"], np.mean(out, 0))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[0, 50_000, 100_000, 200_000, 500_000])
    p.add_argument("--limits", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    p.add_argument("--episodes", type=int, default=30)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    with Pool(28) as pool:
        df = pd.DataFrame(pool.map(job, [(r, s, x, a.episodes) for r in runs for s in a.steps for x in a.limits], chunksize=1))
    print(df.drop(columns="seed").groupby(["step", "limit_cm"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
