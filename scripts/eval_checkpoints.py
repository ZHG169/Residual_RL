"""Re-evaluate every saved checkpoint on fresh episodes: success, failure mode, action size and critic bias over training.

    PYTHONPATH=scripts uv run python scripts/eval_checkpoints.py --runs runs/fig2/rot_0.3 runs/fig2_l2_1.0/rot_0.3 \\
        --out runs/diagnostics/checkpoints_r0.3.csv

still = success with no standing block ever moved by more than STILL_MM or tilted by more than STILL_DEG.
noslide_N = success with the base of the standing blocks never slid by more than N mm; tilting is allowed (it moves the
centre of a block, which is what still measures, but not the middle of its base).
clean = success with the hand never rotated by more than CLEAN_DEG (it was not squeezed in at an angle).
bias = mean over the episode of Q1(s, mu(s)) - true discounted return (see diagnose_critic.py for the tail term).
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from diagnose_critic import mc_returns, rollout
from residual_rl.make_env import hand_kwargs, make_env


CLEAN_DEG = 2.0
STILL_MM, STILL_DEG = 1.0, 1.0
SLIDE_MM = (1, 3, 5, 10)


def bases(e):
    """Middle of the bottom face of each standing block, x and y [m]."""
    return np.array([e.data.body(n).xpos[:2] - 0.05 * e.data.body(n).xmat.reshape(3, 3)[:2, 2] for n in ("left_block", "right_block")])


class Peaks(gym.Wrapper):
    """Largest hand rotation [deg], block movement [mm], sliding of a block's base [mm] and block tilt [deg] since the last reset."""

    def reset(self, **kwargs):
        self.peak = self.move = self.tilt = self.slide = 0.0
        out = self.env.reset(**kwargs)
        self.base0 = bases(self.unwrapped)
        return out

    def step(self, action):
        out = self.env.step(action)
        i = out[-1]
        self.peak = max(self.peak, np.degrees(i["hand_rot"]))
        self.move = max(self.move, 1000 * i["move_left"], 1000 * i["move_right"])
        self.tilt = max(self.tilt, np.degrees(abs(i["tilt_left"])), np.degrees(abs(i["tilt_right"])))
        self.slide = max(self.slide, 1000 * np.linalg.norm(bases(self.unwrapped) - self.base0, axis=1).max())
        return out


def run(job):
    group, method, ckpt, cfg, episodes, first = job
    torch.set_num_threads(1)
    env = make_env(residual=method == "residual", block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   move_penalty=cfg.get("move_penalty", 0.0),
                   hand_max_speed=cfg.get("hand_max_speed", 1.0), robot=cfg.get("robot", "floating"), scene=cfg.get("scene", "v1"),
                   **hand_kwargs(cfg))
    env = Peaks(env)
    model = TD3.load(ckpt, device="cpu")
    rows = []
    for ep in range(episodes):
        S, U, R, succ = rollout(env, lambda o: model.predict(o, deterministic=True)[0], first + ep)
        with torch.no_grad():
            q = model.critic.q1_forward(torch.as_tensor(S), torch.as_tensor(U)).numpy()[:, 0]
        rows.append(dict(success=float(succ), clean=float(succ and env.peak <= CLEAN_DEG), peak_hand_deg=env.peak,
                         still=float(succ and env.move <= STILL_MM and env.tilt <= STILL_DEG), peak_move=env.move, peak_tilt=env.tilt,
                         peak_slide=env.slide, **{f"noslide_{n}": float(succ and env.slide <= n) for n in SLIDE_MM},
                         ret=R.sum(), u=np.linalg.norm(U, axis=1).mean(), sat=(np.abs(U) > 0.95).mean(),
                         bias=(q - mc_returns(R, cfg.get("gamma", 0.99))).mean(), r_last=R[-1]))
    m = pd.DataFrame(rows).mean().to_dict()
    return dict(group=group, method=method, seed=cfg["seed"], step=int(ckpt.stem.split("_")[1]), **m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--first-seed", type=int, default=50_000, help="disjoint from the training evals (10_000+)")
    p.add_argument("--workers", type=int, default=28)
    a = p.parse_args()
    jobs = [(r, m, c, json.loads((c.parents[1] / "config.json").read_text()), a.episodes, a.first_seed)
            for r in a.runs for m in ("residual", "rl") for c in sorted(Path(r).glob(f"{m}/seed_*/checkpoints/*.zip"))]
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(run, jobs, chunksize=1)).sort_values(["group", "method", "seed", "step"])
    df.to_csv(a.out, index=False)
    print(f"saved {a.out} ({len(df)} checkpoints)")


if __name__ == "__main__":
    main()
