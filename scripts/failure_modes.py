"""How do the saved checkpoints fail?  Deterministic policy, no exploration noise.

    PYTHONPATH=.:scripts uv run python scripts/failure_modes.py --runs <dir with residual/ and rl/> --out runs/diagnostics/failure.csv

hover = final distance > 3 cm with no block toppled; topple = a block tilted by more than 0.5 rad at any time.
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


def run(job):
    ckpt, episodes = job
    torch.set_num_threads(1)
    c = json.loads((ckpt.parents[1] / "config.json").read_text())
    env = make_env(residual=c["method"] == "residual", block_rotation_range=c["block_rotation"], tilt_penalty=c["tilt_penalty"],
                   hand_max_speed=c["hand_max_speed"], robot=c["robot"], scene=c["scene"], **hand_kwargs(c))
    model = TD3.load(ckpt, device="cpu")
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=50_000 + ep)
        done, tilt, near, U, Q = False, 0.0, np.inf, [], []
        while not done:
            u = model.predict(obs, deterministic=True)[0]
            with torch.no_grad():
                Q.append(float(model.critic.q1_forward(torch.as_tensor(obs)[None], torch.as_tensor(u)[None])))
            obs, _, term, trunc, i = env.step(u)
            done = term or trunc
            U.append(np.abs(u))
            tilt, near = max(tilt, abs(i["tilt_left"]), abs(i["tilt_right"])), min(near, i["dist"])
        rel = obs[9:12] * 2.0  # held block relative to the goal [cm]
        rows.append(dict(success=i["is_success"], topple=tilt > 0.5, hover=i["dist"] > 0.03 and tilt <= 0.5,
                         dist_cm=i["dist"] * 100, near_cm=near * 100, x=rel[0], y=rel[1], z=rel[2],
                         u=np.mean(U), sat=np.mean(np.array(U) > 0.95), q_pos=np.mean(np.array(Q) > 0), q0=Q[0]))
    m = pd.DataFrame(rows).astype(float).mean().to_dict()
    return dict(method=c["method"], seed=c["seed"], step=int(ckpt.stem.split("_")[1]), **m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    jobs = [(c, a.episodes) for c in sorted(Path(a.runs).glob("*/seed_*/checkpoints/*.zip"))]
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(run, jobs, chunksize=1)).sort_values(["method", "seed", "step"])
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(df.groupby(["method", "step"]).mean().drop(columns="seed").round(2).to_string())
    print(df[df.step == df.groupby(["method", "seed"]).step.transform("max")].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
