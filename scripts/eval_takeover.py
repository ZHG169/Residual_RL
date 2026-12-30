"""Does the residual assist pi_H or replace it?  Deterministic policy at the last checkpoint of every residual seed.

    PYTHONPATH=.:scripts uv run python scripts/eval_takeover.py --runs <dir with residual/> --out runs/diagnostics/takeover.csv

both / pi_H / alone   success with residual + pi_H, with pi_H only, and with pi_H switched off
size                  mean |residual| / mean |pi_H|, in executed units, until the block first gets within 1 cm of the goal
reversed              share of those steps and axes where pi_H asks for more than 0.05 and the sum goes the other way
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
    d, episodes = job
    torch.set_num_threads(1)
    c = json.loads((d / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=c["block_rotation"], tilt_penalty=c["tilt_penalty"],
                   hand_max_speed=c["hand_max_speed"], robot=c["robot"], scene=c["scene"], **hand_kwargs(c))
    model = TD3.load(d / "model.zip", device="cpu")
    pi_h = env.controller
    zero = np.zeros(3, np.float32)
    row = dict(seed=c["seed"])
    for name in ("both", "pi_H", "alone"):
        succ, res, hand = [], [], []
        for ep in range(episodes):
            obs, _ = env.reset(seed=50_000 + ep)
            done, near = False, False
            while not done:
                a = zero if name == "pi_H" else model.predict(obs, deterministic=True)[0]
                if name == "both" and not near:
                    res.append(env.scale * a)
                    hand.append(pi_h(obs))
                if name == "alone":  # step the wrapped env directly, without pi_H
                    obs, _, term, trunc, i = env.env.step(env.scale * a)
                else:
                    obs, _, term, trunc, i = env.step(a)
                done, near = term or trunc, near or i["dist"] < 0.01
            succ.append(i["is_success"])
        row[name] = np.mean(succ)
        if name == "both":
            res, hand = np.array(res), np.array(hand)
            row["size"] = np.abs(res).mean() / np.abs(hand).mean()
            m = np.abs(hand) > 0.05
            row["reversed"] = ((res + hand) * hand < 0)[m].mean()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    dirs = sorted(f.parent for f in Path(a.runs).glob("residual/seed_*/model.zip"))
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(run, [(d, a.episodes) for d in dirs], chunksize=1)).sort_values("seed")
    df.to_csv(a.out, index=False)
    print(df.round(2).to_string(index=False))
    print(df.drop(columns="seed").mean().round(2).to_string())


if __name__ == "__main__":
    main()
