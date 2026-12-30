"""Follow one state-action pair: input, output, Q, training target, and how its Q grew over the checkpoints.

    PYTHONPATH=.:scripts uv run python scripts/trace_q.py --run runs/tune/<tag>/rot_0.0/residual/seed_6 --t 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

GROUPS = {"hand": (0, 3), "force": (3, 6), "torque": (6, 9), "held": (9, 12), "left": (12, 15), "right": (15, 18), "goal": (18, 21)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--step", type=int, default=500_000)
    p.add_argument("--t", type=int, default=0)
    p.add_argument("--seed", type=int, default=90_000)
    a = p.parse_args()
    torch.set_num_threads(4)
    np.set_printoptions(precision=3, suppress=True)
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    load = lambda s: TD3.load(run / "checkpoints" / f"model_{s}_steps.zip", device="cpu")  # noqa: E731
    T = lambda x: torch.as_tensor(np.atleast_2d(x), dtype=torch.float32)  # noqa: E731

    @torch.no_grad()
    def Q(m, o, u, target=False):
        return np.stack([q.numpy()[:, 0] for q in (m.critic_target if target else m.critic)(T(o), T(u))])

    @torch.no_grad()
    def pi(m, o, target=False):
        return (m.actor_target if target else m.actor)(T(o)).numpy()

    m = load(a.step)
    o, _ = env.reset(seed=a.seed)
    S, U, H, R = [o], [], [], []
    for _ in range(100):
        u = pi(m, o)[0]
        H.append(env.controller(o)), U.append(u)
        o, r, *_ = env.step(u)
        S.append(o), R.append(r)
    S, U, R = np.array(S), np.array(U), np.array(R)
    s, u, s2 = S[a.t], U[a.t], S[a.t + 1]

    print("INPUT (network units)")
    for g, (i, j) in GROUPS.items():
        print(f"  {g:7s}", s[i:j])
    print("OUTPUT u", u, "| pi_H", H[a.t], "| executed", np.clip(u + H[a.t], -1, 1))
    nq = Q(m, s2, pi(m, s2, True), True)[:, 0]
    print(f"Q1, Q2 = {Q(m, s, u)[:, 0]}  r = {R[a.t]:.3f}  next target Q = {nq}  y = r + 0.99*min = {R[a.t] + 0.99 * nq.min():.2f}")

    q = Q(m, S[:-1], U).min(0)
    nx = Q(m, S[1:], pi(m, S[1:], True), True).min(0)
    print("\nalong the episode: t, r, Q, y, y - Q")
    for t in (0, 1, 2, 5, 10, 20, 30, 50, 70, 90, 99):
        print(f"  {t:3d} {R[t]:7.3f} {q[t]:8.2f} {R[t] + 0.99 * nx[t]:8.2f} {R[t] + 0.99 * nx[t] - q[t]:7.2f}")

    print("\nsame state, other actions (min of both critics)")
    rnd = np.random.default_rng(0).uniform(-1, 1, (1000, 3))
    qr = Q(m, np.repeat(s[None], 1000, 0), rnd).min(0)
    print(f"  policy {Q(m, s, u).min():.2f} | u=0 {Q(m, s, np.zeros(3)).min():.2f} | random mean {qr.mean():.2f}, min {qr.min():.2f}, max {qr.max():.2f}")

    print("\nsame action, one input group replaced by its episode mean -> change of Q")
    for g, (i, j) in GROUPS.items():
        x = s.copy()
        x[i:j] = S[:, i:j].mean(0)
        print(f"  {g:7s} {Q(m, x, u).min() - Q(m, s, u).min():+.2f}")

    print("\nthis same input and action through training: step, Q of this action, Q of that checkpoint's own action, critic weight norm, last-layer bias")
    for st in list(range(10_000, 200_000, 10_000)) + list(range(200_000, a.step + 1, 50_000)):
        k = load(st)
        w = sum(float((x ** 2).sum()) for x in k.critic.qf0.parameters()) ** 0.5
        print(f"  {st:7d} {Q(k, s, u).min():8.2f} {Q(k, s, pi(k, s)).min():8.2f} {w:8.2f} {float(k.critic.qf0[-1].bias):7.3f}   own action {pi(k, s)[0]}")


if __name__ == "__main__":
    main()
