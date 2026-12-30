"""Where does the critic's underestimation come from?  TD3's target at s' is min(Q1, Q2)(s', mu(s') + clip(N(0, 0.2), 0.5)).
Split the gap to Q1(s', mu(s')) into the smoothing part and the min part.  A gap d at every step lowers Q by up to
gamma * d / (1 - gamma) = 99 d in the steady state (upper bound: it assumes that the same gap holds along the whole path).
Online networks are used in place of the target networks (tau 0.005: they follow within a few hundred updates).

    PYTHONPATH=.:scripts .venv/bin/python scripts/critic_deficit.py > runs/diagnostics/critic_deficit.txt
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

RUNS = {"31 (n0, 1mm)": "sawyer_v5_r0_gap1_n0_lam0.1", "35 (n0.1, 3mm)": "sawyer_v5_r0_gap3_n0.1_lam0.1",
        "36 (n0.1, 2mm, P0.3)": "sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3"}
STEPS, EPISODES, SAMPLES = (20_000, 60_000, 100_000, 200_000), 3, 64


def run(job):
    test, seed, step = job
    torch.set_num_threads(1)
    torch.manual_seed(0)
    d = Path("runs/tune") / RUNS[test] / "rot_0.0/residual" / f"seed_{seed}"
    cfg = json.loads((d / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=0.0, tilt_penalty=cfg["tilt_penalty"], robot=cfg["robot"],
                   scene=cfg["scene"], hand_max_speed=cfg["hand_max_speed"], **hand_kwargs(cfg))
    model = TD3.load(d / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    S, ok = [], []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=50_000 + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            S.append(obs)
            done = term or trunc
        ok.append(info["is_success"])
    s = torch.as_tensor(np.array(S), dtype=torch.float32)
    with torch.no_grad():
        mu = model.actor(s)
        q1, q2 = model.critic(s, mu)
        S2, M2 = s.repeat(SAMPLES, 1), mu.repeat(SAMPLES, 1)
        out = dict(test=test, seed=seed, step=step, success=np.mean(ok), Q1=q1.mean().item(), min_only=(q1 - torch.min(q1, q2)).mean().item())
        for sig in (0.1, 0.2):
            a = (M2 + (torch.randn_like(M2) * sig).clamp(-0.5, 0.5)).clamp(-1, 1)
            p1, p2 = model.critic(S2, a)
            out[f"smooth{sig}"] = (q1.mean() - (p1.mean() + p2.mean()) / 2 - (q1 - q2).mean() / 2).item()
            out[f"total{sig}"] = (q1.mean() - torch.min(p1, p2).mean()).item()
    out["99*total0.2"] = 99 * out["total0.2"]
    return out


if __name__ == "__main__":
    with Pool(16) as pool:
        df = pd.DataFrame(pool.map(run, [(t, s, k) for t in RUNS for s in range(10) for k in STEPS], chunksize=1))
    print("mean over 10 seeds\n", df.groupby(["test", "step"]).mean().drop(columns="seed").round(3).to_string())
    bias = pd.concat([pd.read_csv(f"runs/diagnostics/checkpoints_{r}.csv").query("method == 'residual'").groupby(["seed", "step"]).bias.mean()
                      .reset_index().assign(test=t) for t, r in RUNS.items()])
    m = df.merge(bias, on=["test", "seed", "step"])
    print("\nbias (Q - true)\n", m.pivot_table(index="step", columns="test", values="bias").round(2).to_string())
    last = m[m.step == 200_000]
    rank = lambda d: round(d.bias.rank().corr(d["total0.2"].rank()), 2)
    print("\nrank correlation of bias with total0.2:", rank(m), " 200K only:", rank(last),
          " 200K within each test:", {t: rank(g) for t, g in last.groupby("test")})
