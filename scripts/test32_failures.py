"""Why do seeds of test 32 (lambda 0.3) stop inserting?  Where the hand ends, what pi_H and the residual command there,
and, from that same place, what is really better: keep following the policy, or residual 0 (pi_H alone) for the same
number of steps - against what the critic says about those two actions.

    PYTHONPATH=.:scripts .venv/bin/python scripts/test32_failures.py > runs/diagnostics/test32_failures.txt
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

R = Path("runs/tune/sawyer_v5_r0_gap1_n0_lam0.3_500k/rot_0.0")
JOBS = [("residual", s, k) for s in (0, 3, 7, 1) for k in (0, 10_000, 50_000, 150_000, 200_000, 300_000, 400_000, 450_000, 500_000)]
JOBS += [("rl", s, 500_000) for s in range(10)]
EPISODES, SWITCH, GAMMA = 10, 50, 0.99


def episode(env, seed, act, switch=None):
    """switch=t: from step t on use residual 0."""
    obs, _ = env.reset(seed=seed)
    S, U, RW, done, info, t, tilt = [], [], [], False, {}, 0, 0.0
    while not done:
        u = act(obs) if switch is None or t < switch else np.zeros(3, np.float32)
        S.append(obs); U.append(u)
        obs, r, term, trunc, info = env.step(u)
        RW.append(r); done = term or trunc; t += 1
        tilt = max(tilt, np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"]))))
    return np.array(S), np.array(U), np.array(RW), float(info["is_success"]), tilt


def run(job):
    method, seed, step = job
    torch.set_num_threads(1)
    d = R / method / f"seed_{seed}"
    cfg = json.loads((d / "config.json").read_text())
    env = make_env(residual=method == "residual", block_rotation_range=0.0, tilt_penalty=cfg["tilt_penalty"], robot=cfg["robot"],
                   scene=cfg["scene"], hand_max_speed=cfg["hand_max_speed"], **hand_kwargs(cfg))
    model = TD3.load(d / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    act = lambda o: model.predict(o, deterministic=True)[0]
    rows = []
    for ep in range(EPISODES):
        S, U, RW, ok, tilt = episode(env, 50_000 + ep, act)
        z = S[-1][9:12]
        row = dict(success=ok, tilt=tilt, x=z[0], y=z[1], z=z[2], ux=U[-20:, 0].mean(), uy=U[-20:, 1].mean(), uz=U[-20:, 2].mean())
        if method == "residual":
            hand = np.array([env.controller(s) for s in S[-20:]])
            row["piH_z"] = hand[:, 2].mean()
            _, _, R2, ok2, _ = episode(env, 50_000 + ep, act, SWITCH)
            g = GAMMA ** np.arange(len(RW) - SWITCH)
            row.update(true_stay=(g * RW[SWITCH:]).sum(), true_piH=(g[: len(R2) - SWITCH] * R2[SWITCH:]).sum(), piH_ok=ok2)
            with torch.no_grad():
                s = torch.as_tensor(S[SWITCH:SWITCH + 1])
                row["Q_stay"] = model.critic.q1_forward(s, torch.as_tensor(U[SWITCH:SWITCH + 1])).item()
                row["Q_piH"] = model.critic.q1_forward(s, torch.zeros(1, 3)).item()
        rows.append(row)
    return dict(method=method, seed=seed, step=step, **pd.DataFrame(rows).mean().to_dict())


if __name__ == "__main__":
    with Pool(10) as pool:
        df = pd.DataFrame(pool.map(run, JOBS, chunksize=1))
    from residual_rl.envs.block_insert import POS_SCALE
    df[["x", "y", "z"]] *= 100 * POS_SCALE  # cm from the goal
    print(df[df.method == "residual"].round(2).to_string(index=False))
    print(df[df.method == "rl"].dropna(axis=1).round(2).to_string(index=False))
