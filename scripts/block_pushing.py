"""Test 28: how far does each final policy push the standing blocks, when, and how sensitive is the strict rule to its limit?

    PYTHONPATH=.:scripts .venv/bin/python scripts/block_pushing.py > runs/diagnostics/block_pushing.txt
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

R = Path("runs/tune/sawyer_v2_r0_gap1_n0/rot_0.0")
LIMITS = [0.5, 1, 2, 3, 5, 10, 20]


def run(job):
    method, seed = job
    torch.set_num_threads(1)
    cfg = json.loads((R / ("residual" if method == "pi_H" else method) / f"seed_{seed}" / "config.json").read_text())
    env = make_env(residual=method != "rl", block_rotation_range=0.0, tilt_penalty=cfg["tilt_penalty"], robot="sawyer",
                   scene="v2", hand_max_speed=cfg["hand_max_speed"], **hand_kwargs(cfg))
    model = None if method == "pi_H" else TD3.load(R / method / f"seed_{seed}" / "model.zip", device="cpu")
    rows = []
    for ep in range(50_000, 50_100):
        obs, _ = env.reset(seed=ep)
        done, move, tilt, first, enter, reached, t, ret = False, 0.0, 0.0, None, None, None, 0, 0.0
        while not done:
            act = np.zeros(3, np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(act)
            done, t, ret = term or trunc, t + 1, ret + r
            move = max(move, 1000 * info["move_left"], 1000 * info["move_right"])
            tilt = max(tilt, np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"]))))
            if first is None and move > 1:
                first = t
            if reached is None and info["dist"] < 0.01:
                reached = t
        rows.append(dict(method=method, seed=seed, success=info["is_success"], move=move, tilt=tilt, t_push=first, t_reach=reached,
                         dist=1000 * info["dist"], ret=ret))
    return rows


if __name__ == "__main__":
    jobs = [("pi_H", 0)] + [(m, s) for m in ("residual", "rl") for s in range(10)]
    with Pool(21) as pool:
        df = pd.DataFrame([x for rows in pool.map(run, jobs, chunksize=1) for x in rows])
    print("success with peak movement below the limit [mm] and tilt < 1 deg")
    print(pd.DataFrame({f"{l} mm": (df.success & (df.move <= l) & (df.tilt <= 1)).groupby(df.method).mean() for l in LIMITS}).round(2).to_string())
    print("\nsame without a tilt limit")
    print(pd.DataFrame({f"{l} mm": (df.success & (df.move <= l)).groupby(df.method).mean() for l in LIMITS}).round(2).to_string())
    print("\nmean per seed (t_push: first step with movement > 1 mm; t_reach: first step within 1 cm of the goal; dist: final [mm])")
    print(df.groupby(["method", "seed"])[["success", "move", "tilt", "t_push", "t_reach", "dist", "ret"]].mean().round(2).to_string())
