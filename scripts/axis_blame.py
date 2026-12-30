"""Which axis of the learned residual costs success?  Replace one axis at a time by 0 (pi_H alone) or by a hand-written residual.

    PYTHONPATH=.:scripts uv run python scripts/axis_blame.py --runs runs/tune/<tag>/rot_0.0/residual --step 300000
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import POS_SCALE
from y_signal import build

CASES = ["policy", "pi_H", "x=0", "y=0", "z=0", "xy=0", "x=ref", "y=ref", "xy=ref", "only xy=ref"]


def job(args):
    run, step, case, episodes = args
    torch.set_num_threads(1)
    _, env = build(run)
    m = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    rows = []
    for ep in range(episodes):
        o, _ = env.reset(seed=110_000 + ep)
        R, zs = 0.0, []
        for _ in range(100):
            u = m.predict(o, deterministic=True)[0].copy()
            h = np.array(env.controller(o))
            ref = np.clip(-o[9:12] * POS_SCALE / 0.01, -0.5, 0.5) - h  # executed motion straight to the visible goal
            if case in ("pi_H", "only xy=ref"):
                u[:] = 0
            axes, _, val = case.replace("only ", "").partition("=")
            if val:
                for a in axes:
                    i = "xyz".index(a)
                    u[i] = 0 if val == "0" else ref[i]
            o, r, *_, info = env.step(u.astype(np.float32))
            R += r
            zs.append(np.clip(u + h, -1, 1)[2])
        p = o[9:12] * POS_SCALE * 1000
        tilt = max(abs(info["tilt_left"]), abs(info["tilt_right"])) > 0.1
        rows.append(dict(case=case, seed=run.name, ep=ep, success=info["is_success"], ret=R, ex=abs(p[0]), ey=abs(p[1]), z=p[2], tilt=tilt,
                         uz=np.mean(zs[-20:]), ux_res=u[0], uz_res=u[2], fz=o[5] * 10, high=not info["is_success"] and not tilt and p[2] > 10))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--step", type=int, default=300_000)
    p.add_argument("--episodes", type=int, default=40)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    with Pool(30) as pool:
        d = pd.DataFrame(sum(pool.imap_unordered(job, [(r, a.step, c, a.episodes) for c in CASES for r in runs]), []))
    pd.set_option("display.width", 200)
    print(d.groupby("case")[["success", "ret", "ex", "ey", "z", "tilt", "high"]].mean().loc[CASES].round(2).to_string())
    print(d.pivot_table(index="seed", columns="case", values="success")[CASES].round(2).to_string())
    h = d[(d.case == "policy") & d.high]
    print(f"\npolicy, stuck above (n={len(h)}): height quantiles", h.z.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(0).tolist())
    zone = pd.cut(h.z, [10, 45, 60, 300], labels=["1-4.5 cm (in the gap)", "4.5-6 cm (on top)", ">6 cm (free air)"])
    print(h.groupby(zone, observed=True).agg(n=("ex", "size"), ex=("ex", "median"), ey=("ey", "median"), uz=("uz", "mean"), fz=("fz", "median")).round(2).to_string())


if __name__ == "__main__":
    main()
