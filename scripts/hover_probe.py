"""Hovering policies: is the hover point a fixed point, is leaving it better, and does the critic know?

    PYTHONPATH=.:scripts uv run python scripts/hover_probe.py --runs runs/tune/<tag>/rot_0.0/residual --step 500000 --fig figures/learned_<tag>.png

- fixed point: motion of the held block over the last 30 steps and spread of the end point over episodes
- release: same episode, residual switched off (u = 0) from step 50 on; true return of steps 50-99 against carrying on
- critic: at the step-50 state, does Q prefer u = 0 / a full push down over the policy's own output?
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import POS_SCALE
from residual_rl.make_env import hand_kwargs, make_env

SEED0, SWITCH = 60_000, 50


def job(args):
    run, step, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu") if step else None

    def episode(seed, release):
        obs, _ = env.reset(seed=seed)
        P, R, at, done, t = [obs[9:12] * POS_SCALE * 100], [], None, False, 0
        while not done:
            u = model.predict(obs, deterministic=True)[0] if step and not (release and t >= SWITCH) else np.zeros(3, np.float32)
            if t == SWITCH:
                at = obs.copy()
            obs, r, term, trunc, info = env.step(u)
            P.append(obs[9:12] * POS_SCALE * 100), R.append(r)
            done, t = term or trunc, t + 1
        return np.array(P), np.sum(R[SWITCH:]), at, info["is_success"]

    rows, paths = [], []
    for ep in range(episodes):
        P, G, s, _ = episode(SEED0 + ep, False)
        paths.append(P)
        row = dict(seed=run.name, z50=P[SWITCH, 2], drift=np.linalg.norm(P[-1] - P[-31]), end_x=P[-1, 0], end_y=P[-1, 1], end_z=P[-1, 2])
        if step:
            _, G0, _, succ0 = episode(SEED0 + ep, True)
            with torch.no_grad():
                o = torch.as_tensor(s[None], dtype=torch.float32)
                u = model.actor(o)
                down = u.clone()
                down[:, 2] = -1
                q = lambda a: float(torch.min(*model.critic(o, a)))  # noqa: E731
                row.update(true_gain_release=G0 - G, success_release=succ0, q_pi=q(u), q_zero=q(torch.zeros_like(u)), q_down=q(down))
        rows.append(row)
    return step, run.name, rows, np.array(paths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[0, 50_000, 100_000, 500_000])
    p.add_argument("--fig", required=True)
    p.add_argument("--episodes", type=int, default=30)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    with Pool(24) as pool:
        res = pool.map(job, [(r, s, a.episodes) for s in a.steps for r in runs], chunksize=1)

    for s in a.steps[1:]:
        d = pd.DataFrame([x for st, _, rows, _ in res if st == s for x in rows])
        d["critic_prefers_zero"], d["critic_prefers_down"] = d.q_zero > d.q_pi, d.q_down > d.q_pi
        d["release_better"] = d.true_gain_release > 0
        g = d.groupby("seed")
        t = g[["z50", "drift", "end_x", "end_y", "end_z", "true_gain_release", "release_better", "success_release", "critic_prefers_zero",
               "critic_prefers_down", "q_pi"]].mean()
        t.insert(5, "end_spread", np.sqrt(g[["end_x", "end_y", "end_z"]].var().sum(axis=1)))
        print(f"\nstep {s} (cm; returns over steps 50-99)\n" + pd.concat([t, t.mean().to_frame("MEAN").T]).round(2).to_string())

    fig, axes = plt.subplots(1, len(a.steps), figsize=(3.6 * len(a.steps), 3.8), sharey=True)
    for ax, s in zip(axes, a.steps):
        for st, _, _, P in res:
            if st == s:
                ax.plot(np.median(P[:, :, 2], axis=0), color="#eb6834" if s else "#6b6a64", lw=1.4, alpha=0.7)
        ax.axhline(0, color="#1f1f1e", lw=1, ls="--")
        ax.axhspan(0, 4.5, color="#2a78d6", alpha=0.08, lw=0)
        ax.set_title("pi_H only" if s == 0 else f"Residual RL, {s // 1000}K", loc="left", fontsize=11)
        ax.set_xlabel("Step in episode")
        ax.grid(color="#e4e3dd", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Held block height above goal [cm]")
    axes[0].text(2, 0.2, "goal", fontsize=8)
    axes[0].text(2, 3.8, "inside the gap", fontsize=8, color="#2a78d6")
    fig.suptitle("One line per seed (median of episodes)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.fig, dpi=150)


if __name__ == "__main__":
    main()
