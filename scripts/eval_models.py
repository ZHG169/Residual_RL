"""Re-evaluate final Residual RL models on fresh episodes: success, failure mode and residual size, next to pi_H.

    uv run python scripts/eval_models.py --runs runs/tune/r0.3_l2_1.0/rot_0.3 runs/fig2/rot_0.3 --out runs/diagnostics/eval_r0.3.csv
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import make_env


def run(job):
    group, seed_dir, cfg, episodes, first = job
    torch.set_num_threads(1)
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg.get("hand_max_speed", 1.0), robot=cfg.get("robot", "floating"), scene=cfg.get("scene", "v1"))
    model = TD3.load(seed_dir / "model.zip", device="cpu") if seed_dir else None
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=first + ep)
        done, ret, u = False, 0.0, []
        while not done:
            act = model.predict(obs, deterministic=True)[0] if model else np.zeros(3, np.float32)
            u.append(np.linalg.norm(act))
            obs, r, term, trunc, info = env.step(act)
            ret += r
            done = term or trunc
        rows.append(dict(group=group, seed=seed_dir.name[5:] if seed_dir else "-", ep=ep, success=float(info["is_success"]),
                         ret=ret, dist_cm=info["dist"] * 100, tilt=max(abs(info["tilt_left"]), abs(info["tilt_right"])),
                         u=np.mean(u)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="directories containing residual/seed_*")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--first-seed", type=int, default=50_000, help="disjoint from the training evals (10_000+)")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()

    jobs = []
    for r in a.runs:
        for d in sorted(Path(r).glob("residual/seed_*")):
            if (d / "model.zip").exists():
                jobs.append((r, d, json.loads((d / "config.json").read_text()), a.episodes, a.first_seed))
    jobs.append(("pi_H", None, jobs[0][2], a.episodes, a.first_seed))
    with Pool(a.workers) as pool:
        df = pd.DataFrame([row for rows in pool.map(run, jobs, chunksize=1) for row in rows])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    df["dist<1cm"], df["tilt>0.1"] = df.dist_cm < 1, df.tilt > 0.1
    df["placed_but_fail"] = df["dist<1cm"] & (df.success == 0)
    print(df.groupby(["group", "seed"])[["success", "ret", "u", "dist_cm", "dist<1cm", "tilt>0.1", "placed_but_fail"]].mean().round(2))


if __name__ == "__main__":
    main()
