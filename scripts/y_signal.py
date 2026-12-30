"""Why does the critic not learn y?  Signal in the reward (simulator) against what the critic believes, per axis.

    PYTHONPATH=.:scripts uv run python scripts/y_signal.py --runs runs/tune/<tag>/rot_0.0/residual --out runs/diagnostics/y_signal.csv

1. Reward only: a hand-written controller that ends a fixed offset away from the goal in x or y -> return and success.
2. Same state, one executed step of 5 mm toward the goal against 5 mm away from it on one axis, then the learned policy again:
   difference of the true discounted reward (150 more steps, then the last reward forever) and of the critic.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import POS_SCALE
from residual_rl.make_env import hand_kwargs, make_env

GAMMA, TIMES, TAIL = 0.99, (2, 8, 15, 30, 60), 150


def build(run):
    cfg = json.loads((run / "config.json").read_text())
    return cfg, make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                         hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))


def offset_job(args):
    run, axis, off, episodes = args
    _, env = build(run)
    out = []
    for ep in range(episodes):
        o, _ = env.reset(seed=120_000 + ep)
        ret, disc = 0.0, 0.0
        for t in range(100):
            e = o[9:12] * POS_SCALE
            e[axis] -= off * (1 if ep % 2 else -1)
            u = np.clip(-e / 0.01, -0.5, 0.5)
            if np.abs(e[:2]).max() > 0.002:
                u[2] = max(u[2], 0.0) if e[2] < 0.06 else u[2]
            o, r, *_, info = env.step((u - env.controller(o)).astype(np.float32))
            ret += r
            disc += GAMMA**t * r
        out.append([ret, disc + GAMMA**100 * r / (1 - GAMMA), info["is_success"]])
    return dict(axis="xyz"[axis], off_mm=off * 1000, **dict(zip(["ret", "true_Q0", "success"], np.mean(out, 0))))


def push_job(args):
    run, step, ep = args
    torch.set_num_threads(1)
    _, env = build(run)
    m = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    mu = lambda o: m.predict(o, deterministic=True)[0]  # noqa: E731

    def play(t0, axis=None, sign=0.0):
        """state at t0, the action taken there, discounted reward from t0 on"""
        o, _ = env.reset(seed=120_000 + ep)
        for _ in range(t0):
            o, *_ = env.step(mu(o))
        s, u = o.copy(), mu(o).copy()
        if axis is None:
            return s
        u[axis] = np.clip(0.5 * sign - env.controller(o)[axis], -1, 1)
        g, a = 0.0, u
        for t in range(TAIL):
            o, r, *_ = env.step(a)
            g += GAMMA**t * r
            if t == 0:
                first = r
            a = mu(o)
        return u, g + GAMMA**TAIL * r / (1 - GAMMA), first

    rows = []
    for t0 in TIMES:
        s = play(t0)
        err = -s[9:12] * POS_SCALE
        for i, name in enumerate("xyz"):
            if abs(err[i]) < 0.003:
                continue
            (u1, g1, r1), (u0, g0, r0) = play(t0, i, np.sign(err[i])), play(t0, i, -np.sign(err[i]))
            with torch.no_grad():
                q = torch.cat(m.critic(torch.as_tensor(np.stack([s, s])), torch.as_tensor(np.stack([u1, u0]), dtype=torch.float32)), 1).numpy()
            rows.append(dict(seed=run.name, step=step, ep=ep, t=t0, axis=name, err_mm=abs(err[i]) * 1000, height_cm=-err[2] * 100,
                             true=g1 - g0, first=r1 - r0, critic=q[0].min() - q[1].min(), q1=q[0, 0] - q[1, 0], disagree=abs(q[0, 0] - q[0, 1]),
                             actor=np.clip(mu(s)[i] + env.controller(s)[i], -1, 1) * np.sign(err[i])))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[50_000, 300_000])
    p.add_argument("--episodes", type=int, default=12)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    with Pool(30) as pool:
        off = pd.DataFrame(pool.map(offset_job, [(runs[0], i, x, 20) for i in (0, 1) for x in (0, 0.003, 0.006, 0.009, 0.012)], chunksize=1))
        d = pd.DataFrame(sum(pool.imap_unordered(push_job, [(r, s, e) for r in runs for s in a.steps for e in range(a.episodes)]), []))
    d.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print("1. final offset, hand-written controller\n", off.round(3).to_string(index=False))
    d["zone"] = np.where(d.height_cm > 5.5, "air", "low")

    def stat(g):
        return pd.Series(dict(n=len(g), true_med=g.true.median(), true_abs=g.true.abs().median(), first_med=g["first"].median(), critic_med=g.critic.median(), critic_abs=g.critic.abs().median(),
                              true_pos=(g.true > 0).mean(), critic_pos=(g.critic > 0).mean(), same_sign=((g.critic > 0) == (g.true > 0)).mean(),
                              corr=g[["true", "critic"]].corr("spearman").iloc[0, 1], disagree=g.disagree.median(), actor_toward=(g.actor > 0).mean()))

    print("\n2. toward - away, all", d.groupby(["step", "axis"]).apply(stat, include_groups=False).round(3).to_string(), sep="\n")
    print("\n   by zone", d.groupby(["step", "zone", "axis"]).apply(stat, include_groups=False).round(3).to_string(), sep="\n")


if __name__ == "__main__":
    main()
