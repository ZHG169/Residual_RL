"""Evaluate the hand-engineered controller alone on the Fig. 4 sweeps -> runs/hand.csv

    uv run python scripts/eval_hand.py --episodes 100
"""

import argparse
import csv

import numpy as np

from residual_rl.make_env import make_env
from run_experiments import MUS, ROTATIONS, SIGMAS
from train import evaluate


class ZeroResidual:
    def predict(self, obs, deterministic=True):
        return np.zeros(3, dtype=np.float32), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--tilt-penalty", type=float, default=0.1)
    a = p.parse_args()

    settings = (
        [("fig4a", r, dict(block_rotation_range=r)) for r in ROTATIONS]
        + [("fig4b", s, dict(noise_sigma=s)) for s in SIGMAS]
        + [("fig4c", m, dict(noise_mu=m, noise_sigma=0.05)) for m in MUS]
    )
    with open("runs/hand.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp", "param", "success_rate", "avg_return"])
        for exp, val, kw in settings:
            env = make_env(residual=True, tilt_penalty=a.tilt_penalty, **kw)
            s, r = evaluate(ZeroResidual(), env, a.episodes, seed=10_000)
            w.writerow([exp, val, s, r])
            print(f"{exp} {val:5.3f} success={s:.2f} return={r:.2f}", flush=True)


if __name__ == "__main__":
    main()
