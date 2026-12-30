"""How much would a larger lambda (Eq. 6) cost the policies we already have?  No training: split the return of the final
policies of test 28 into distance and tilt, then recompute it for other values of lambda.

    PYTHONPATH=.:scripts .venv/bin/python scripts/lambda_effect.py > runs/diagnostics/lambda_effect.txt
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
LAMBDAS = [0.1, 0.3, 1, 3, 10]


def run(job):
    method, seed = job
    torch.set_num_threads(1)
    cfg = json.loads((R / ("rl" if method == "rl" else "residual") / f"seed_{seed}" / "config.json").read_text())
    env = make_env(residual=method != "rl", block_rotation_range=0.0, tilt_penalty=0.0, robot=cfg["robot"],
                   scene=cfg["scene"], hand_max_speed=cfg["hand_max_speed"], **hand_kwargs(cfg))
    model = None if method == "pi_H" else TD3.load(R / method / f"seed_{seed}" / "model.zip", device="cpu")
    rows = []
    for ep in range(50_000, 50_030):
        obs, _ = env.reset(seed=ep)
        done, dist, tilts, move = False, 0.0, [], 0.0
        while not done:
            act = np.zeros(3, np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc
            dist += r
            tilts.append(abs(info["tilt_left"]) + abs(info["tilt_right"]))
            move = max(move, 1000 * info["move_left"], 1000 * info["move_right"])
        t = np.array(tilts)
        rows.append(dict(method=method, seed=seed, move=move, peak_tilt=np.degrees(t.max()), steps_tilted=(t > np.radians(0.5)).sum(),
                         dist=dist, tilt_sum=t.sum(), **{f"lam {l}": dist - l * t.sum() for l in LAMBDAS}))
    return rows


if __name__ == "__main__":
    jobs = [("pi_H", 0)] + [(m, s) for m in ("residual", "rl") for s in range(10)]
    with Pool(4) as pool:
        df = pd.DataFrame([x for rows in pool.map(run, jobs, chunksize=1) for x in rows])
    print("mean per seed: peak movement [mm], peak tilt sum [deg], steps with tilt sum > 0.5 deg, distance part of the return,")
    print("sum of tilts [rad], and the return for each lambda")
    print(df.groupby(["method", "seed"]).mean().round(3).to_string())
