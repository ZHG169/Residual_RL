"""Why does the learned z residual cancel pi_H's descent?

    PYTHONPATH=.:scripts uv run python scripts/z_blame.py --runs runs/tune/<tag>/rot_0.0/residual

A. When: z residual of every checkpoint on one fixed set of states (hand-written descents, block over / in the gap).
B. Which inputs: 300K policy, states where it cancels a descent; replace one input group by its value in a clean descent at the same height.
C. Is the critic right: same state, go down 5 mm against stay for k steps, then the policy again; simulator against critic.
D. pi_H's aim error is not in the observation: hand-written residuals that know pi_H's output against ones that do not.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import POS_SCALE
from y_signal import GAMMA, TAIL, build

GROUPS = {"height": [2, 11], "x": [0, 9], "y": [1, 10], "force": [3, 4, 5], "torque": [6, 7, 8], "blocks": [12, 13, 14, 15, 16, 17]}


def load(run, step):
    torch.set_num_threads(1)
    return TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")


def mm(o):
    return o[..., 9:12] * POS_SCALE * 1000


def executed(u, h):
    return np.clip(u + h, -1, 1)


def bank(run, episodes=30):
    """Clean descents: straight to the goal, xy first, 5 mm per step."""
    _, env = build(run)
    S, H = [], []
    for ep in range(episodes):
        o, _ = env.reset(seed=130_000 + ep)
        for _ in range(50):
            h = np.array(env.controller(o))
            u = np.clip(-o[9:12] * POS_SCALE / 0.01, -0.5, 0.5)
            if np.abs(mm(o)[:2]).max() > 2 and mm(o)[2] < 70:
                u[2] = 0
            S.append(o.copy()), H.append(h)
            o, *_ = env.step((u - h).astype(np.float32))
    S, H = np.array(S), np.array(H)
    keep = (np.abs(mm(S)[:, :2]).max(1) < 3) & (mm(S)[:, 2] > 5)
    return S[keep], H[keep]


def when_job(a):
    run, step, S, H = a
    m = load(run, step)
    u = m.predict(S, deterministic=True)[0][:, 2]
    z = mm(S)[:, 2]
    out = []
    for name, k in (("gap 0.5-4.5cm", z < 45), ("air >4.5cm", z >= 45)):
        out.append(dict(seed=run.name, step=step, zone=name, uz_res=u[k].mean(), uz_exec=executed(u[k], H[k, 2]).mean(), up=(u[k] > 0.1).mean()))
    return out


def barrier_job(a):
    """Clean states: executed z per 1 cm height bin; a bin at or above 0 stops the descent."""
    run, step, S, H = a
    ex = executed(load(run, step).predict(S, deterministic=True)[0][:, 2], H[:, 2])
    b = (mm(S)[:, 2] // 10).astype(int)
    m = pd.Series(ex).groupby(b).mean()
    return dict(seed=run.name, step=step, blocked=(m > -0.05).any(), **{f"{i}cm": m.get(i, np.nan) for i in range(12)})


def rollout(run, step, episodes):
    """on-policy states"""
    _, env = build(run)
    m = load(run, step)
    S, U, H, T = [], [], [], []
    for ep in range(episodes):
        o, _ = env.reset(seed=110_000 + ep)
        for t in range(100):
            u = m.predict(o, deterministic=True)[0]
            S.append(o.copy()), U.append(u.copy()), H.append(np.array(env.controller(o))), T.append((ep, t))
            o, *_ = env.step(u)
    return m, np.array(S), np.array(U), np.array(H), np.array(T)


def inputs_job(a):
    run, step, S0 = a
    m, S, U, H, _ = rollout(run, step, 20)
    z = mm(S)[:, 2]
    ex = executed(U, H)[:, 2]
    k = (H[:, 2] < -0.1) & (ex > -0.05) & (z > 10)  # pi_H goes down, the sum does not
    rows = [dict(seed=run.name, group="share cancelled", v=k.sum() / max(1, ((H[:, 2] < -0.1) & (z > 10)).sum()), n=k.sum())]
    if k.sum() < 10:
        return rows
    ref = S0[np.abs(mm(S0)[:, 2][None] - z[k][:, None]).argmin(1)]
    base = U[k, 2].mean()
    rows.append(dict(seed=run.name, group="uz as is", v=base, n=k.sum()))
    for g, idx in GROUPS.items():
        X = S[k].copy()
        X[:, idx] = ref[:, idx]
        rows.append(dict(seed=run.name, group=g, v=m.predict(X, deterministic=True)[0][:, 2].mean() - base, n=k.sum()))
    rows.append(dict(seed=run.name, group="all", v=m.predict(ref, deterministic=True)[0][:, 2].mean() - base, n=k.sum()))
    return rows


def critic_job(a):
    run, step, ep = a
    _, env = build(run)
    m = load(run, step)
    mu = lambda o: m.predict(o, deterministic=True)[0]  # noqa: E731

    def replay(t0):
        o, _ = env.reset(seed=110_000 + ep)
        for _ in range(t0):
            o, *_ = env.step(mu(o))
        return o

    def play(t0, uz, k):
        o, g = replay(t0), 0.0
        first = None
        for t in range(TAIL):
            u = mu(o).copy()
            if t < k:
                u[2] = np.clip(uz - env.controller(o)[2], -1, 1)
            first = u if first is None else first
            o, r, *_ = env.step(u)
            g += GAMMA**t * r
        return first, g + GAMMA**TAIL * r / (1 - GAMMA)

    rows = []
    for t0 in (3, 8, 15, 30, 60):
        o = replay(t0)
        p = mm(o)
        if p[2] < 10:
            continue
        for k in (1, 10):
            (ud, gd), (us, gs) = play(t0, -0.5, k), play(t0, 0.0, k)
            with torch.no_grad():
                q = torch.min(*m.critic(torch.as_tensor(np.stack([o, o])), torch.as_tensor(np.stack([ud, us]), dtype=torch.float32))).numpy().ravel()
            rows.append(dict(seed=run.name, t=t0, k=k, over=abs(p[0]) < 3, z=p[2], uz=executed(mu(o), env.controller(o))[2], true=gd - gs, critic=q[0] - q[1]))
    return rows


def blind_job(a):
    run, case, ep = a
    _, env = build(run)
    o, _ = env.reset(seed=110_000 + ep)
    R = 0.0
    for _ in range(100):
        h = np.array(env.controller(o))
        p = mm(o) / 10  # cm
        if case == "knows pi_H":
            u = np.clip(-p, -0.5, 0.5) - h
        elif case == "pi_H alone":
            u = np.zeros(3)
        else:
            gain = float(case.split()[-1])
            u = np.clip(-gain * p, -1, 1)
            if case.startswith("blind xy "):
                u[2] = 0
            elif np.abs(p[:2]).max() > 0.25 and p[2] < 7:
                u[2] = 0.3 if p[2] < 5.5 else 0.0
        o, r, *_, info = env.step(u.astype(np.float32))
        R += r
    p = np.abs(mm(o))
    return dict(case=case, success=info["is_success"], ret=R, ex=p[0], ey=p[1], z=p[2])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--step", type=int, default=300_000)
    a = p.parse_args()
    runs = sorted(Path(a.runs).glob("seed_*"))
    pd.set_option("display.width", 200)
    S0, H0 = bank(runs[0])
    print("bank", len(S0), "pi_H z", H0[:, 2].mean().round(2))
    steps = [10_000, 20_000, 30_000, 50_000, 80_000, 120_000, 160_000, 200_000, 250_000, 300_000]
    with Pool(30) as pool:
        d = pd.DataFrame(sum(pool.map(when_job, [(r, s, S0, H0) for r in runs for s in steps], chunksize=1), []))
        print("\nA. same clean states, every checkpoint\n", d.groupby(["zone", "step"])[["uz_res", "uz_exec", "up"]].mean().round(2).to_string())
        print(d[d.zone.str.startswith("gap")].pivot_table(index="seed", columns="step", values="uz_res").round(2).to_string())
        b = pd.DataFrame(pool.map(barrier_job, [(r, s, S0, H0) for r in runs for s in steps], chunksize=1))
        print("\nseeds whose clean descent is stopped at some height\n", b.groupby("step").blocked.sum().to_string())
        print("seeds stopped per height bin\n", (b.set_index("step").filter(like="cm") > -0.05).groupby("step").sum().to_string())
        print(b[b.step == a.step].drop(columns="step").round(2).to_string(index=False))
        d = pd.DataFrame(sum(pool.map(inputs_job, [(r, a.step, S0) for r in runs], chunksize=1), []))
        print("\nB. change of the z residual when one input group is made clean\n", d.pivot_table(index="seed", columns="group", values="v").round(2).to_string())
        print(d.groupby("group").v.agg(["mean", "median"]).round(2).to_string())
        d = pd.DataFrame(sum(pool.imap_unordered(critic_job, [(r, a.step, e) for r in runs for e in range(20)]), []))
        g = lambda x: pd.Series(dict(n=len(x), true_mean=x.true.mean(), true_med=x.true.median(), critic_med=x.critic.median(), down_better=(x.true > 0).mean(), critic_down=(x.critic > 0).mean(), agree=((x.true > 0) == (x.critic > 0)).mean()))  # noqa: E731
        print("\nC. down - stay (over = x error < 3 mm)\n", d.groupby(["k", "over"]).apply(g, include_groups=False).round(3).to_string())
        d["height"] = pd.cut(d.z, [10, 20, 45, 95, 250], labels=["1-2", "2-4.5", "4.5-9.5", ">9.5 cm"])
        print(d.groupby(["k", "height"], observed=True).apply(g, include_groups=False).round(3).to_string())
        d["held"] = d.uz > -0.05
        print("policy's own action does not go down here\n", d[d.held].groupby(["k", "height"], observed=True).apply(g, include_groups=False).round(3).to_string())
        cases = ["pi_H alone", "knows pi_H", "blind xy 1", "blind xy 3", "blind xyz 1", "blind xyz 3"]
        d = pd.DataFrame(pool.map(blind_job, [(runs[0], c, e) for c in cases for e in range(100)], chunksize=5))
        print("\nD. hand-written residuals\n", d.groupby("case").mean().loc[cases].round(2).to_string())


if __name__ == "__main__":
    main()
