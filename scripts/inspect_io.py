"""What does the residual policy see, and what does it output?  Looks only at input -> output, not at the critic.

    PYTHONPATH=.:scripts uv run python scripts/inspect_io.py --runs runs/tune/<tag>/rot_0.0/residual --out runs/diagnostics/io_<tag>.csv

1. inputs: range of every observation entry over the policy's own episodes
2. response: executed residual push in y against the visible y error, next to a hand-written reference (push to the goal)
3. intervention: same states, only the y position of hand + held block is moved; how does the output change?
4. ablation: roll out with one input group replaced by its mean; which inputs does the policy need?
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

NAMES = [f"{g}_{a}" for g in ("hand", "force", "torque", "held", "left", "right", "goal") for a in "xyz"]
GROUPS = {"hand+held": [0, 1, 2, 9, 10, 11], "force": [3, 4, 5], "torque": [6, 7, 8], "blocks": list(range(12, 18))}
HAND_Y, HELD_Y, HELD_Z = 1, 10, 11
SEED0 = 50_000


def rollout(run, episodes, freeze=None, mean=None):
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(run / "model.zip", device="cpu")
    rows, succ = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=SEED0 + ep)
        off, done, t = env.controller._offset.copy(), False, 0
        while not done:
            seen = obs.copy()
            if freeze is not None:
                seen[freeze] = mean[freeze]
            u = model.predict(seen, deterministic=True)[0]
            rows.append([ep, t, off[1], *obs, *u, *env.controller(obs)])
            obs, _, term, trunc, info = env.step(u)
            done, t = term or trunc, t + 1
        succ.append(info["is_success"])
    return model, np.array(rows), float(np.mean(succ)), cfg["residual_scale"]


def job(args):
    run, episodes = args
    torch.set_num_threads(1)
    model, rows, succ, scale = rollout(run, episodes)
    obs = rows[:, 3:24].astype(np.float32)
    act = lambda o: model.actor(torch.as_tensor(o)).detach().numpy()  # noqa: E731
    shift = {}
    for mm in (-10, -5, 0, 5, 10):
        o = obs.copy()
        o[:, [HAND_Y, HELD_Y]] += mm / 1000 / POS_SCALE
        shift[mm] = act(o)[:, 1]
    abl = {g: rollout(run, episodes, idx, obs.mean(0))[2] for g, idx in GROUPS.items()}
    return run.name, rows, succ, scale, shift, abl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    runs = sorted(d for d in Path(a.runs).glob("seed_*") if (d / "model.zip").exists())
    with Pool(a.workers) as pool:
        res = pool.map(job, [(r, a.episodes) for r in runs], chunksize=1)

    cols = ["seed", "ep", "t", "aim_y"] + NAMES + ["u_x", "u_y", "u_z", "pih_x", "pih_y", "pih_z"]
    df = pd.concat([pd.DataFrame(r[1], columns=cols[1:]).assign(seed=r[0]) for r in res])[cols]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.5g")
    scale = res[0][3]

    print("\n1. INPUTS (as the network receives them)")
    print(df[NAMES].describe(percentiles=[0.01, 0.99]).T[["mean", "std", "1%", "99%"]].round(3).to_string())

    y = df.held_y * POS_SCALE * 1000
    push = df.u_y * scale * 10  # mm per step
    ref = (-0.7 * y / 3).clip(-1, 1) * scale * 10
    late = df.t >= 50
    print("\n2. RESPONSE, steps 50-99: visible y error [mm] -> executed residual push in y [mm/step]")
    b = pd.cut(y[late], [-15, -9, -6, -3, -1, 1, 3, 6, 9, 15])
    print(pd.DataFrame({"n": push[late].groupby(b, observed=True).size(), "policy": push[late].groupby(b, observed=True).mean(),
                        "std": push[late].groupby(b, observed=True).std(), "pi_H": (df.pih_y[late] * 10).groupby(b, observed=True).mean(),
                        "reference": ref[late].groupby(b, observed=True).mean()}).round(2).to_string())

    print("\n3. INTERVENTION: same states, hand + held block moved in y -> mean change of the push [mm/step]")
    for name, sel in [("above the gap (z > 45 mm)", df.held_z * POS_SCALE > 0.045), ("in the gap   (z < 45 mm)", df.held_z * POS_SCALE <= 0.045)]:
        used = [r for r in res if sel[df.seed == r[0]].any()]
        if not used:
            print(name, "never reached")
            continue
        parts = {mm: np.mean([(r[4][mm] - r[4][0])[sel[df.seed == r[0]].values].mean() for r in used]) * scale * 10 for mm in res[0][4]}
        print(name, {f"{k:+d}mm": round(float(v), 2) for k, v in parts.items()})
    print("\n4. ABLATION and per-seed slope (push change for +10 mm; negative = corrects)")
    print(pd.DataFrame([{"seed": r[0], "success": r[2], "slope": (r[4][10] - r[4][0]).mean() * scale * 10,
                         **{f"no {g}": v for g, v in r[5].items()}} for r in res]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
