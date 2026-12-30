"""Is a stronger push worth it for the actor?  Same state, one step with a different u_y, then the learned policy again:
true change of the discounted return (simulator) vs the critic's change vs the action L2 the actor pays.

    PYTHONPATH=.:scripts uv run python scripts/value_of_push.py --runs runs/tune/<tag>/rot_0.0/residual
Everything is printed in unscaled reward units (metres).  Also compares whole-episode returns with a hand-written residual.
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

GAMMA, T0, SEED0 = 0.99, 40, 50_000


def reference(obs):
    """hand-written residual: push x and y to the visible goal (diagnosis only)"""
    u = np.clip(-0.7 * obs[9:12] * POS_SCALE / 0.003, -1, 1).astype(np.float32)
    u[2] = 0
    return u


def job(args):
    run, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    k = cfg.get("reward_scale", 1.0)
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    model = TD3.load(run / "model.zip", device="cpu")
    mu = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    q = lambda o, u: float(model.critic.q1_forward(torch.as_tensor(o)[None], torch.as_tensor(u)[None]).detach()) / k  # noqa: E731

    def play(ep, policy, push=None):
        obs, _ = env.reset(seed=SEED0 + ep)
        G, R, t, done, at = 0.0, 0.0, 0, False, None
        while not done:
            u = policy(obs)
            if t == T0:
                at = obs.copy()
                if push is not None:
                    u = u.copy()
                    u[1] = push
            obs, r, term, trunc, info = env.step(u)
            R += r
            if t >= T0:
                G += GAMMA ** (t - T0) * r
            done, t = term or trunc, t + 1
        return G, R, info, at

    one, whole = [], []
    for ep in range(episodes):
        _, R, info, s = play(ep, mu)
        aim = env.controller._offset[1]
        _, R_ref, info_ref, _ = play(ep, reference)
        whole.append([run.name, abs(aim) * 1000, R, R_ref, info["is_success"], info_ref["is_success"]])
        if abs(aim) < 0.006:
            continue
        good = -np.sign(aim)  # direction towards the true goal
        a0, a1 = mu(s), mu(s)
        a0[1], a1[1] = 0.0, good
        one.append([run.name, play(ep, mu, good)[0] - play(ep, mu, 0.0)[0], q(s, a1) - q(s, a0), cfg["action_l2"] / k / 3,
                    good * mu(s)[1]])
    return one, whole


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    runs = sorted(d for d in Path(a.runs).glob("seed_*") if (d / "model.zip").exists())
    with Pool(a.workers) as pool:
        res = pool.map(job, [(r, a.episodes) for r in runs], chunksize=1)
    d = pd.DataFrame([x for r in res for x in r[0]], columns=["seed", "true_gain", "critic_gain", "l2_cost", "u_towards_goal"])
    print(f"\nONE full corrective step (u_y: 0 -> 1) at t = {T0}, aim error in y > 6 mm, n = {len(d)}")
    print(d.groupby("seed").mean().round(4).to_string())
    print(d.drop(columns="seed").agg(["mean", "median", "std"]).round(4).to_string())
    print("critic gain has the right sign: %.2f, true gain > 0: %.2f" % ((d.critic_gain > 0).mean(), (d.true_gain > 0).mean()))
    w = pd.DataFrame([x for r in res for x in r[1]], columns=["seed", "aim", "policy", "reference", "succ_policy", "succ_ref"])
    print("\nWHOLE episode, undiscounted return, by |aim error in y| [mm]")
    print(w.drop(columns="seed").groupby(pd.cut(w.aim, [0, 3, 6, 9, 12]), observed=True).mean().round(2).to_string())


if __name__ == "__main__":
    main()
