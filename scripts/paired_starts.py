"""Tests 36 and 37 (2 mm, P gain 0.3): episode by episode, does Residual RL fix the starts pi_H fails on, and which does it break?

    OMP_NUM_THREADS=1 PYTHONPATH=.:scripts .venv/bin/python scripts/paired_starts.py        # test 36
    OMP_NUM_THREADS=1 PYTHONPATH=.:scripts .venv/bin/python scripts/paired_starts.py 37     # test 37

Same 100 starts as eval_checkpoints.py (seeds 50000-50099), exploration off.  x, y, z = final held block position - goal [mm].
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

TEST = sys.argv[1] if len(sys.argv) > 1 else "36"
ROOT = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3" + {"36": "", "37": "_tn0.1"}[TEST]) / "rot_0.0/residual"
OUT = f"runs/diagnostics/paired_starts_test{TEST}.csv"


def run(job):
    seed, step = job
    torch.set_num_threads(1)
    d = ROOT / f"seed_{max(seed, 0)}"
    cfg = json.loads((d / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(next((d / "checkpoints").glob(f"*_{step}*.zip")), device="cpu") if seed >= 0 else None
    rows = []
    for start in range(50_000, 50_100):
        obs, _ = env.reset(seed=start)
        done = False
        while not done:
            u = model.predict(obs, deterministic=True)[0] if model else np.zeros(3, np.float32)
            obs, _, term, trunc, info = env.step(u)
            done = term or trunc
        e = env.unwrapped
        x, y, z = 1000 * (e.ee_pos() - e._goal)
        rows.append(dict(seed=seed, step=step, start=start, success=int(info["is_success"]), x=x, y=y, z=z,
                         tilt=np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"])))))
    return rows


def main():
    jobs = [(-1, 0)] + [(s, t) for t in (50_000, 200_000) for s in range(10)]
    with Pool(21) as pool:
        df = pd.DataFrame(sum(pool.map(run, jobs, chunksize=1), []))
    df.to_csv(OUT, index=False)
    hand = df[df.seed < 0].set_index("start").success
    df["hand"] = df.start.map(hand)
    print("pi_H", int(hand.sum()), "/ 100")
    print(df[df.seed >= 0].groupby(["step", "hand"]).success.agg(["sum", "count"]))
    f = df[(df.success == 0)]
    print(f.groupby(["step", "seed"])[["x", "y", "z", "tilt"]].agg(["mean", "min", "max"]).round(1).to_string())
    print(f.groupby(["step", "seed"]).size())


if __name__ == "__main__":
    main()
