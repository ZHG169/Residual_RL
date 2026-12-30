"""Diagnose why Residual RL degrades below pi_H (Fig. 2): is the critic wrong?

For each trained residual model, from the same initial states:
  * roll out the learned policy (pi_H + mu)       -> true discounted return G^mu
  * roll out pi_H alone (residual = 0)            -> true discounted return G^H
and query the critic:
  * Q(s, mu(s)) vs G^mu along the rollout          -> over/under-estimation
  * Q(s0, mu(s0)) - Q(s0, 0) vs G0^mu - G0^H       -> does the critic rank mu above pi_H correctly?
  * dQ/du at u = mu(s) and at u = 0                -> where the actor gradient points
  * |mu(s)|, saturation                            -> size of the learned residual

    PYTHONPATH=scripts uv run python scripts/diagnose_critic.py --runs runs/fig2 --out runs/diagnostics/critic_fig2.csv

G_t is the truncated return plus a tail r_{T-1} * gamma^(T-t) / (1-gamma): SB3 bootstraps at
time-limit truncation, so the critic estimates the infinite-horizon value.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import make_env


def rollout(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    S, U, R = [], [], []
    done, info = False, {}
    while not done:
        u = policy(obs)
        S.append(obs), U.append(u)
        obs, r, term, trunc, info = env.step(u)
        R.append(r)
        done = term or trunc
    return np.array(S, np.float32), np.array(U, np.float32), np.array(R), info["is_success"]


def mc_returns(R, gamma):
    T = len(R)
    G = np.empty(T)
    acc = R[-1] / (1 - gamma)  # tail: stays at the final reward
    for t in reversed(range(T)):
        acc = R[t] + gamma * acc
        G[t] = acc
    return G


def critic_q_grad(model, S, U):
    s = torch.as_tensor(S)
    u = torch.as_tensor(U).requires_grad_(True)
    q1, q2 = model.critic(s, u)
    (g,) = torch.autograd.grad(q1.sum(), u)
    return q1.detach().numpy()[:, 0], q2.detach().numpy()[:, 0], g.numpy()


def diagnose(run_dir: Path, episodes: int, gamma: float):
    cfg = json.loads((run_dir / "config.json").read_text())
    model = TD3.load(run_dir / "model.zip", device="cpu")
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg.get("hand_max_speed", 1.0), robot=cfg.get("robot", "floating"), scene=cfg.get("scene", "v1"))
    mu = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    zero = lambda o: np.zeros(3, np.float32)  # noqa: E731

    rows = []
    for ep in range(episodes):
        seed = 10_000 + ep
        S, U, R, succ_mu = rollout(env, mu, seed)
        SH, _, RH, succ_h = rollout(env, zero, seed)
        G, GH = mc_returns(R, gamma), mc_returns(RH, gamma)

        q1, q2, g_mu = critic_q_grad(model, S, U)  # on the learned policy's own trajectory
        q1h0, _, g_zero = critic_q_grad(model, SH, np.zeros_like(U[: len(SH)]))  # u = 0 on pi_H's trajectory
        q1_mu_s0, _, _ = critic_q_grad(model, S[:1], U[:1])

        rows.append(dict(
            ep=ep,
            succ_mu=float(succ_mu), succ_h=float(succ_h),
            G0_mu=G[0], G0_h=GH[0],
            Q0_mu=float(q1_mu_s0[0]), Q0_zero=float(q1h0[0]),  # same s0 for both rollouts
            overest_mean=float(np.mean(q1 - G)),               # Q(s,mu(s)) - G^mu over the episode
            overest_min_mean=float(np.mean(np.minimum(q1, q2) - G)),
            twin_gap=float(np.mean(np.abs(q1 - q2))),
            grad_mu=float(np.mean(np.linalg.norm(g_mu, axis=1))),    # |dQ/du| at u = mu(s)
            grad_zero=float(np.mean(np.linalg.norm(g_zero, axis=1))),  # |dQ/du| at u = 0 along pi_H
            act_norm=float(np.mean(np.linalg.norm(U, axis=1))),        # residual size [cm/step]
            act_sat=float(np.mean(np.abs(U) > 0.95)),
        ))
    return cfg, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/fig2")
    p.add_argument("--out", default="runs/diagnostics/critic_fig2.csv")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--gamma", type=float, default=0.99)
    a = p.parse_args()
    torch.set_num_threads(1)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted((d for d in Path(a.runs).glob("rot_*/residual/seed_*") if d.is_dir()), key=lambda d: (d.parents[1].name, int(d.name[5:])))
    fields = None
    with open(out, "w", newline="") as f:
        for d in run_dirs:
            cfg, rows = diagnose(d, a.episodes, a.gamma)
            for r in rows:
                r = dict(rot=cfg["block_rotation"], seed=cfg["seed"], **r)
                if fields is None:
                    fields = list(r)
                    w = csv.DictWriter(f, fields)
                    w.writeheader()
                w.writerow(r)
            f.flush()
            m = {k: np.mean([r[k] for r in rows]) for k in rows[0] if k != "ep"}
            print(f"rot={cfg['block_rotation']} seed={cfg['seed']}: succ {m['succ_mu']:.2f} (pi_H {m['succ_h']:.2f}) | "
                  f"G0 {m['G0_mu']:.1f} vs pi_H {m['G0_h']:.1f} | Q0 {m['Q0_mu']:.1f} vs Q(s0,0) {m['Q0_zero']:.1f} | "
                  f"overest {m['overest_mean']:+.1f} | |dQ/du| mu {m['grad_mu']:.2f} zero {m['grad_zero']:.2f} | "
                  f"|u| {m['act_norm']:.2f}", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
