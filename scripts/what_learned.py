"""What has the residual policy learned?  Input -> output -> motion, for several checkpoints of every seed.

    PYTHONPATH=.:scripts uv run python scripts/what_learned.py --runs runs/tune/<tag>/rot_0.0/residual --out runs/diagnostics/learned_<tag>.csv

For each checkpoint (and pi_H alone, step 0) on the same episodes:
- motion: where the held block ends up, return split into its distance and tilt parts, topples
- output: mean and saturation per axis, how much of pi_H's motion is cancelled
- use of inputs: output change when one input group is shuffled between states (0 = ignored)
- response: output slope against the visible x / y error, and the output for an aligned block above the gap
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

GROUPS = {"xy": [0, 1, 9, 10], "z": [2, 11], "force": [3, 4, 5], "torque": [6, 7, 8], "blocks": list(range(12, 18))}
SEED0 = 60_000


def job(args):
    run, step, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu") if step else None
    act = lambda o: model.actor(torch.as_tensor(o, dtype=torch.float32)).detach().numpy()  # noqa: E731
    O, U, H, E = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=SEED0 + ep)
        done, ret, dist = False, 0.0, 0.0
        while not done:
            u = act(obs[None])[0] if step else np.zeros(3, np.float32)
            O.append(obs.copy()), U.append(u), H.append(np.array(env.controller(obs)))
            obs, r, term, trunc, info = env.step(u)
            ret, dist, done = ret + r, dist + info["dist"], term or trunc
        e = obs[9:12] * POS_SCALE * 100
        E.append([ret, -dist, ret + dist, info["is_success"], max(info["tilt_left"], info["tilt_right"]) > 0.5, *e])
    O, U, H, E = map(np.array, (O, U, H, E))
    m = E.mean(0)
    row = dict(seed=run.name, step=step, ret=m[0], ret_dist=m[1], ret_tilt=m[2], success=m[3], topple=m[4],
               end_x=m[5], end_y=m[6], end_z=m[7], sd_x=E[:, 5].std(), sd_y=E[:, 6].std(), sd_z=E[:, 7].std(),
               force99=np.percentile(np.abs(O[:, 3:6]), 99))
    if step:
        rng = np.random.default_rng(0)
        total = np.clip(U * cfg["residual_scale"] + H, -1, 1)
        for i, a in enumerate("xyz"):
            row[f"u_{a}"], row[f"sat_{a}"], row[f"sd_u_{a}"] = U[:, i].mean(), (np.abs(U[:, i]) > 0.99).mean(), U[:, i].std()
            row[f"pih_{a}"], row[f"tot_{a}"] = H[:, i].mean(), total[:, i].mean()
        for g, idx in GROUPS.items():
            o = O.copy()
            o[:, idx] = O[rng.permutation(len(O))][:, idx]
            row[f"use_{g}"] = np.abs(act(o) - U).mean()
        for i, a in enumerate("xy"):  # +-5 mm around every visited state
            hi, lo = O.copy(), O.copy()
            hi[:, [i, 9 + i]] += 0.005 / POS_SCALE
            lo[:, [i, 9 + i]] -= 0.005 / POS_SCALE
            row[f"slope_{a}"] = (act(hi) - act(lo))[:, i].mean() * 10  # mm/step for +10 mm
        o = O.copy()  # aligned with the goal, quiet force sensor, height as visited
        o[:, [0, 1, 9, 10]] = 0
        o[:, 3:9] = np.median(O[:, 3:9], axis=0)
        for i, a in enumerate("xyz"):
            row[f"aligned_{a}"] = act(o)[:, i].mean() * 10
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[0, 10_000, 50_000, 100_000, 200_000, 300_000, 500_000])
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(job, [(r, s, a.episodes) for r in runs for s in a.steps], chunksize=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    g = df.drop(columns="seed").groupby("step").mean()
    print("mean over seeds\n" + g.T.round(3).to_string())
    print("\nlast checkpoint per seed\n" + df[df.step == max(a.steps)].drop(columns="step").set_index("seed").T.round(2).to_string())


if __name__ == "__main__":
    main()
