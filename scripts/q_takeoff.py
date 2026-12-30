"""The jump of Q: which states carry the largest Q just before it?  All earlier checkpoints' noisy rollouts stand in for the replay buffer.

    PYTHONPATH=.:scripts uv run python scripts/q_takeoff.py --runs runs/tune/<tag>/rot_0.0/residual

Takeoff = first checkpoint where the median Q over that pool is more than 5 above its lowest value so far.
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

LAST = 400_000


def job(args):
    run, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    load = lambda s: TD3.load(run / "checkpoints" / f"model_{s}_steps.zip", device="cpu")  # noqa: E731
    rng = np.random.default_rng(0)
    S, U, N, R, X, best, hist = [], [], [], [], [], np.inf, []
    for step in range(10_000, LAST + 1, 10_000):
        m = load(step)
        for ep in range(episodes):
            o, _ = env.reset(seed=int(rng.integers(1 << 30)))
            b0, sig = o[12:18].copy(), cfg["expl_noise_mix"][ep % 3]
            for t in range(100):
                u = np.clip(m.predict(o, deterministic=True)[0] + rng.normal(0, sig, 3), -1, 1).astype(np.float32)
                S.append(o), U.append(u)
                o2, r, *_, info = env.step(u)
                X.append([step, t, np.abs((o[12:18] - b0).reshape(2, 3)).max() * POS_SCALE * 100, max(abs(info["tilt_left"]), abs(info["tilt_right"])),
                          *(o[9:12] * POS_SCALE * 100), np.abs(o[3:9]).max(), np.linalg.norm((o[9:12] - o[0:3]) - [0, 0, -2.4]) * POS_SCALE * 100])
                N.append(o2), R.append(r)
                o = o2
        with torch.no_grad():
            T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32)  # noqa: E731
            q = torch.min(*m.critic(T(S), T(U))).numpy()[:, 0]
            y = np.array(R) + 0.99 * torch.min(*m.critic_target(T(N), m.actor_target(T(N)))).numpy()[:, 0]
        hist.append((step, np.median(q), np.percentile(q, 99), q.max()))
        best = min(best, np.median(q))
        d = pd.DataFrame(X, columns=["from_step", "t", "block_moved", "tilt", "x", "y", "z", "force", "slip"]).assign(r=R, q=q, y_minus_q=y - q)
        if np.median(q) > best + 5:
            return run.name, step, hist, prev, d
        prev = d
    return run.name, None, hist, prev, d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--episodes", type=int, default=12)
    a = p.parse_args()
    with Pool(10) as pool:
        res = pool.map(job, [(r, a.episodes) for r in sorted(Path(a.runs).glob("seed_*"))], chunksize=1)
    rows = []
    for name, step, hist, prev, d in res:
        print(name, "takeoff", step, "| step: median / 99% / max Q:", "  ".join(f"{s // 1000}K {m:.1f}/{h:.1f}/{x:.1f}" for s, m, h, x in hist[-5:]))
        if step is None:
            continue
        for when, k in (("before", prev), ("at", d)):
            top = k.q >= k.q.quantile(0.99)
            for lab, g in (("top 1%", k[top]), ("rest", k[~top])):
                rows.append(dict(seed=name[5:], when=when, states=lab, q=g.q.median(), y_minus_q=g.y_minus_q.mean(), block_moved=g.block_moved.median(),
                                 toppled=(g.tilt > 0.5).mean(), abs_x=g.x.abs().median(), abs_y=g.y.abs().median(), z=g.z.median(),
                                 force=g.force.median(), slip=g.slip.median(), r=g.r.median(), age=(step - g.from_step).median() / 1000))
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False))
    print("\nmean over seeds\n" + t.drop(columns="seed").groupby(["when", "states"]).mean().round(2).to_string())


if __name__ == "__main__":
    main()
