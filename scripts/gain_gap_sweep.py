"""pi_H alone for P gain x gap: which one decides whether pi_H is already perfect?  Speed cap 0.5, lambda 0.1.

    PYTHONPATH=.:scripts .venv/bin/python scripts/gain_gap_sweep.py > runs/diagnostics/gain_gap_sweep.txt
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd

from residual_rl.controllers import HandEngineeredController
from residual_rl.make_env import make_env

GAINS = [0.1, 0.2, 0.3, 0.5, 1.0, 1.5]
GAPS = [0.001, 0.0015, 0.002, 0.003]
EPISODES = 100


def run(job):
    gain, gap = job
    env = make_env(residual=False, robot="sawyer", scene="v5", block_gap=gap, tilt_penalty=0.1)
    pi_h = HandEngineeredController(action_scale=env.unwrapped.action_scale, gain=gain, max_speed=0.5)
    rows = []
    for seed in range(50_000, 50_000 + EPISODES):
        obs, _ = env.reset(seed=seed)
        done, ret, tilt = False, 0.0, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(pi_h(obs))
            ret += r
            tilt = max(tilt, np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"]))))
            done = term or trunc
        rows.append(dict(gain=gain, gap_mm=1000 * gap, success=float(info["is_success"]), peak_tilt=tilt, ret=ret))
    return rows


if __name__ == "__main__":
    with Pool(10) as pool:
        df = pd.DataFrame([x for rows in pool.map(run, [(g, c) for g in GAINS for c in GAPS], chunksize=1) for x in rows])
    for k in ("success", "ret", "peak_tilt"):
        print(k)
        print(df.pivot_table(index="gain", columns="gap_mm", values=k).round(2).to_string(), "\n")
