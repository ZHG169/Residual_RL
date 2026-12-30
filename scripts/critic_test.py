"""What makes the critic rank actions correctly?  Fixed policy, only the critic is trained.

For each seed: (1) collect transitions with a frozen checkpoint + exploration noise, (2) measure true one-step
action differences dG in the simulator on held-out episodes, (3) train critics from scratch (same update as
train.py, frozen target actor) under several variants and compare their dQ with dG.

    OMP_NUM_THREADS=1 PYTHONPATH=scripts uv run python scripts/critic_test.py --out runs/diagnostics/critic_test
"""

import argparse
import copy
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3
from torch import nn

from residual_rl.make_env import make_env

STATE = mujoco.mjtState.mjSTATE_INTEGRATION
GAMMA = 0.99
# variant -> (extra observations, target smoothing std)
VARIANTS = {"base": ([], 0.2), "yaw": ([0, 1], 0.2), "tn0.05": ([], 0.05), "yaw_tn0.05": ([0, 1], 0.05),
            "full": (list(range(7)), 0.2)}


def load(a, seed):
    torch.set_num_threads(1)
    env = make_env(residual=True, block_rotation_range=0.3, hand_max_speed=0.5, robot="sawyer", scene="v2")
    model = TD3.load(Path(a.runs) / f"seed_{seed}/checkpoints/model_{a.step}_steps.zip", device="cpu",
                     custom_objects={"buffer_size": 1})
    return env, model, lambda o: model.predict(o, deterministic=True)[0]


def extra(e):
    """What the policy does not observe: block yaw (/0.3), block tilt (/0.1), command lead over the hand (/1 cm)."""
    yaw = []
    for name in e._blocks:
        R = e.data.xmat[e.model.body(name).id].reshape(3, 3)
        yaw.append(np.arctan2(-R[0, 1], R[1, 1]) / 0.3)
    lead = (e.data.mocap_pos[e._mocap_id] - (e.ee_pos() - e._held_offset)) / 0.01
    return np.concatenate([yaw, np.array(e.block_tilts()) / 0.1, lead]).astype(np.float32)


def collect(a, seed):
    env, _, mu = load(a, seed)
    e, rng, D, ep = env.unwrapped, np.random.default_rng(seed), [], 0
    while len(D) < a.transitions:
        o, _ = env.reset(seed=1_000_000 * (seed + 1) + ep)
        x, done, ep = extra(e), False, ep + 1
        while not done:
            u = np.clip(mu(o) + rng.normal(0, 0.1, 3), -1, 1).astype(np.float32)
            o2, r, term, trunc, _ = env.step(u)
            x2 = extra(e)
            D.append(np.concatenate([o, x, u, [r], o2, x2]))  # time limit is not a terminal state (as in SB3)
            o, x, done = o2, x2, term or trunc
    np.save(Path(a.out) / f"data_{seed}.npy", np.array(D[: a.transitions], np.float32))


def probe(a, seed):
    env, _, mu = load(a, seed)
    e, rng, n = env.unwrapped, np.random.default_rng(100 + seed), None
    n = mujoco.mj_stateSize(e.model, STATE)

    def save():
        s = np.zeros(n)
        mujoco.mj_getState(e.model, e.data, s, STATE)
        return s, e._q_target.copy(), env._obs.copy()

    def ret(z, o, u, noise):
        """Discounted return of u, then the policy (+ noise); the last reward is held forever, as the critic bootstraps."""
        mujoco.mj_setState(e.model, e.data, z[0], STATE)
        mujoco.mj_forward(e.model, e.data)
        e._q_target, e._steps, env._obs = z[1].copy(), 0, z[2].copy()
        g, d = 0.0, 1.0
        for t in range(150):
            o, r, *_ = env.step(u if t == 0 else np.clip(mu(o) + noise[t], -1, 1))
            g, d = g + d * r, d * GAMMA
        return g + d * r / (1 - GAMMA)

    rows = []
    for ep in range(a.episodes):
        o, _ = env.reset(seed=60_000 + ep)
        todo = []
        for t in range(61):
            if t in (3, 10, 25, 60):
                todo.append((t, save(), o.copy(), extra(e)))
            o, *_ = env.step(mu(o))
        for t, z, o, x in todo:
            zero = np.zeros((150, 3))
            noise = [rng.normal(0, 0.1, (150, 3)) for _ in range(4)]  # same noise for every action
            u0 = mu(o)
            U = [(0.0, u0), (0.0, u0)] + [(s, np.clip(u0 + rng.normal(0, s, 3), -1, 1).astype(np.float32))
                                          for s in (0.1, 0.4) for _ in range(6)]
            for i, (s, u) in enumerate(U):  # i = 1 repeats u0: its dG must be 0
                rows.append(np.concatenate([[seed, ep, t, i, s, ret(z, o, u, zero),
                                             np.mean([ret(z, o, u, k) for k in noise])], o, x, u]))
    np.save(Path(a.out) / f"probe_{seed}.npy", np.array(rows))


def mlp(n):
    return nn.Sequential(nn.Linear(n, 400), nn.ReLU(), nn.Linear(400, 300), nn.ReLU(), nn.Linear(300, 1))


def fit(a, seed, name):
    _, model, _ = load(a, seed)
    cols, tn = VARIANTS[name]
    D = torch.as_tensor(np.load(Path(a.out) / f"data_{seed}.npy"))
    P = np.load(Path(a.out) / f"probe_{seed}.npy")
    keep = list(range(21)) + [21 + c for c in cols]
    s, u, r, s2 = D[:, :28][:, keep], D[:, 28:31], D[:, 31:32], D[:, 32:60][:, keep]
    with torch.no_grad():
        u2 = torch.cat([model.actor(x) for x in D[:, 32:53].split(10_000)])  # frozen target actor
    torch.manual_seed(seed)
    Q = nn.ModuleList([mlp(len(keep) + 3) for _ in range(2)])
    T = copy.deepcopy(Q)
    opt = torch.optim.Adam(Q.parameters(), lr=3e-4)
    px = torch.as_tensor(np.concatenate([P[:, 7:35][:, keep], P[:, 35:38]], 1), dtype=torch.float32)
    out = []
    for k in range(1, a.updates + 1):
        i = torch.randint(len(D), (128,))
        with torch.no_grad():
            v = (u2[i] + (torch.randn(128, 3) * tn).clamp(-0.5, 0.5)).clamp(-1, 1)
            x2 = torch.cat([s2[i], v], 1)
            y = r[i] + GAMMA * torch.min(T[0](x2), T[1](x2))
        x = torch.cat([s[i], u[i]], 1)
        loss = sum(((q(x) - y) ** 2).mean() for q in Q)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k % 2 == 0:  # policy_delay
            with torch.no_grad():
                torch._foreach_lerp_(list(T.parameters()), list(Q.parameters()), 0.005)
        if k in a.eval_at:
            with torch.no_grad():
                q = [f(px)[:, 0].numpy() for f in Q]
            out.append(pd.DataFrame(dict(variant=name, updates=k, seed=seed, ep=P[:, 1], t=P[:, 2], i=P[:, 3],
                                         sigma=P[:, 4], G=P[:, 5], Gn=P[:, 6], Q1=q[0], Q2=q[1])))
    return pd.concat(out)


def run(job):
    f, *args = job
    return f(*args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/tune/sawyer_v2_r0.3_l2_0.1_lr3e-4_v0.5/rot_0.3/residual")
    p.add_argument("--step", type=int, default=100_000)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--transitions", type=int, default=100_000)
    p.add_argument("--updates", type=int, default=300_000)
    p.add_argument("--eval-at", type=int, nargs="+", default=[50_000, 100_000, 200_000, 300_000])
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--workers", type=int, default=25)
    p.add_argument("--out", default="runs/diagnostics/critic_test")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        pool.map(run, [(f, a, s) for f in (probe, collect) for s in a.seeds], chunksize=1)
        print("data and probes done", flush=True)
        res = []
        for d in pool.imap_unordered(run, [(fit, a, s, v) for v in VARIANTS for s in a.seeds]):
            res.append(d)
            print(f"{len(res)}/{len(VARIANTS) * len(a.seeds)} critics", flush=True)
    pd.concat(res).to_csv(Path(a.out) / "critics.csv", index=False)
    print(f"DONE: saved {a.out}/critics.csv")


if __name__ == "__main__":
    main()
