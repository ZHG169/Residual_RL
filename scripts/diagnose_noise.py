"""Does the critic value a *noisy* version of the policy?

TD3's target uses mu'(s') + clip(N(0, 0.2), -0.5, 0.5) (target policy smoothing), i.e. +-2 mm jitter
per step, while the gap is 3 mm per side.  Roll out pi_H and the learned policy with that jitter
added to the residual action and compare the true discounted return with the critic's Q(s0, mu(s0)).

    PYTHONPATH=scripts uv run python scripts/diagnose_noise.py --out runs/diagnostics/noise_fig2.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import TD3

from diagnose_critic import mc_returns
from residual_rl.make_env import make_env


def run(env, policy, seed, sigma, clip, rng, gamma):
    obs, _ = env.reset(seed=seed)
    R, done, info = [], False, {}
    while not done:
        u = policy(obs)
        if sigma > 0:
            u = np.clip(u + np.clip(rng.normal(0, sigma, 3), -clip, clip), -1, 1).astype(np.float32)
        obs, r, term, trunc, info = env.step(u)
        R.append(r)
        done = term or trunc
    return mc_returns(np.array(R), gamma)[0], float(info["is_success"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/fig2")
    p.add_argument("--out", default="runs/diagnostics/noise_fig2.csv")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    p.add_argument("--clip", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.99)
    a = p.parse_args()
    torch.set_num_threads(1)

    run_dirs = sorted((d for d in Path(a.runs).glob("rot_*/residual/seed_*") if d.is_dir()),
                      key=lambda d: (d.parents[1].name, int(d.name[5:])))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rot", "seed", "policy", "sigma", "G0", "success", "Q0"])
        for d in run_dirs:
            cfg = json.loads((d / "config.json").read_text())
            model = TD3.load(d / "model.zip", device="cpu")
            env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg.get("hand_max_speed", 1.0), robot=cfg.get("robot", "floating"), scene=cfg.get("scene", "v1"))
            policies = {"mu": lambda o: model.predict(o, deterministic=True)[0],
                        "pi_H": lambda o: np.zeros(3, np.float32)}
            for name, pol in policies.items():
                for sigma in a.sigmas:
                    rng = np.random.default_rng(0)
                    for ep in range(a.episodes):
                        seed = 10_000 + ep
                        G0, succ = run(env, pol, seed, sigma, a.clip, rng, a.gamma)
                        s0 = torch.as_tensor(env.reset(seed=seed)[0])[None]
                        with torch.no_grad():
                            u0 = model.actor(s0) if name == "mu" else torch.zeros(1, 3)
                            q0 = float(model.critic.q1_forward(s0, u0))
                        w.writerow([cfg["block_rotation"], cfg["seed"], name, sigma, G0, succ, q0])
            f.flush()
            print(f"done rot={cfg['block_rotation']} seed={cfg['seed']}", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
