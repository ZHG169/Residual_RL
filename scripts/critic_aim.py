"""Free air only (held block > 5.5 cm above the goal, no contact possible): does the critic know that closer is better?

    PYTHONPATH=.:scripts uv run python scripts/critic_aim.py --runs runs/tune/<tag>/rot_0.0/residual

Per axis: Q of an executed 5 mm step toward the goal against 5 mm away from it (other axes: the policy's own output).
0.5 = coin flip.  Only states more than 3 mm off on that axis.  "actor" = share of states where the executed motion goes toward the goal.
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


def job(args):
    run, step, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    k = cfg["residual_scale"]
    O, H = [], []
    for ep in range(episodes):  # states from pi_H + policy
        obs, _ = env.reset(seed=70_000 + ep)
        done = False
        while not done:
            O.append(obs.copy()), H.append(np.array(env.controller(obs)))
            obs, _, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            done = term or trunc
    O, H = np.array(O, np.float32), np.array(H)
    air = O[:, 11] * POS_SCALE > 0.055
    O, H = O[air], H[air]
    row = dict(seed=run.name, step=step, n=len(O), force_median=np.median(np.abs(O[:, 3:6]).max(1)), force99=np.percentile(np.abs(O[:, 3:6]).max(1), 99))
    with torch.no_grad():
        o = torch.as_tensor(O)
        U = model.actor(o).numpy()
        q = lambda a: torch.min(*model.critic(o, torch.as_tensor(a, dtype=torch.float32))).numpy()[:, 0]  # noqa: E731
        for i, a in enumerate("xyz"):
            err = -O[:, 9 + i] * POS_SCALE
            use = np.abs(err) > 0.003
            d = np.sign(err)
            tw, aw = U.copy(), U.copy()
            tw[:, i] = np.clip((0.5 * d - H[:, i]) / k, -1, 1)
            aw[:, i] = np.clip((-0.5 * d - H[:, i]) / k, -1, 1)
            use &= (k * (tw - aw)[:, i] * d) > 0.1
            row[f"critic_{a}"] = (q(tw) > q(aw))[use].mean() if use.any() else np.nan
            row[f"actor_{a}"] = ((np.clip(k * U + H, -1, 1)[:, i] * d) > 0)[use].mean() if use.any() else np.nan
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[10_000, 30_000, 50_000, 100_000, 200_000])
    p.add_argument("--episodes", type=int, default=20)
    a = p.parse_args()
    with Pool(24) as pool:
        df = pd.DataFrame(pool.map(job, [(r, s, a.episodes) for r in sorted(Path(a.runs).glob("seed_*")) for s in a.steps], chunksize=1))
    print(df.drop(columns="seed").groupby("step").mean().round(2).to_string())
    print(df.pivot(index="seed", columns="step", values="critic_x").round(2).to_string())


if __name__ == "__main__":
    main()
