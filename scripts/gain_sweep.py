"""How does the P gain of pi_H (not given in the paper) change what it does?  pi_H alone, no training.

    PYTHONPATH=.:scripts .venv/bin/python scripts/gain_sweep.py > runs/diagnostics/gain_sweep.txt
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd

from residual_rl.controllers import HandEngineeredController
from residual_rl.make_env import make_env

GAINS = [0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
EPISODES = 100


def run(job):
    gain, cap = job
    env = make_env(residual=False, robot="sawyer", scene="v5", block_gap=0.001, tilt_penalty=0.3)
    pi_h = HandEngineeredController(action_scale=env.unwrapped.action_scale, gain=gain, max_speed=cap)
    rows = []
    for seed in range(50_000, 50_000 + EPISODES):
        obs, _ = env.reset(seed=seed)
        done, ret, tilt, first = False, 0.0, 0.0, np.nan
        for t in range(1000):
            obs, r, term, trunc, info = env.step(pi_h(obs))
            ret += r
            tilt = max(tilt, np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"]))))
            if np.isnan(first) and info["dist"] < 0.01:
                first = t + 1
            if term or trunc:
                break
        rows.append(dict(speed_cap=cap, gain=gain, success=float(info["is_success"]), tilt_le_1=float(info["is_success"] and tilt <= 1),
                         peak_tilt=tilt, final_dist_mm=1000 * info["dist"], steps_to_1cm=first, ret_lam0_3=ret))
    return rows


if __name__ == "__main__":
    jobs = [(g, c) for c in (0.5, 1.0) for g in GAINS]
    with Pool(10) as pool:
        df = pd.DataFrame([x for rows in pool.map(run, jobs, chunksize=1) for x in rows])
    print(df.groupby(["speed_cap", "gain"]).mean().round(2).to_string())
