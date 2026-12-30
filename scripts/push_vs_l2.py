"""Is the residual small because of the action L2 or because the critic does not see the benefit?

    PYTHONPATH=.:scripts uv run python scripts/push_vs_l2.py nocap_l2_1.0_qclip nocap_l2_1.0_qclip_ln

Same state, one residual action of 0.3 toward the visible goal against 0.3 away from it on one axis, then the learned policy again.
slope = (toward - away) / 0.6, from the simulator (true discounted reward) and from Q1 (the critic the actor uses).
The actor maximises Q1 - c * mean(u^2), so a slope s is balanced by L2 at u = 3 s / (2 c): the residual that L2 allows.
Both are in training reward units (x --reward-scale).  Only states more than 3 mm off on that axis.
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from y_signal import GAMMA, TAIL, build
from z_blame import load, mm

STEP = int(os.environ.get("STEP", 300_000))  # checkpoint to load

D = 0.3


def job(a):
    run, ep = a
    cfg, env = build(run)
    m = load(run, STEP)
    mu = lambda o: m.predict(o, deterministic=True)[0]  # noqa: E731

    def replay(t0):
        o, _ = env.reset(seed=150_000 + ep)
        for _ in range(t0):
            o, *_ = env.step(mu(o))
        return o

    rows = []
    for t0 in (3, 8, 15, 30, 60):
        s = replay(t0)
        p = mm(s)
        for i, ax in enumerate("xy"):
            if abs(p[i]) < 3:
                continue
            sign = -np.sign(p[i])
            G, U = [], []
            for d in (D, -D):
                o, g = replay(t0), 0.0
                u = mu(o).copy()
                u[i] = d * sign
                U.append(u.copy())
                for t in range(TAIL):
                    o, r, *_ = env.step(u)
                    g += GAMMA**t * r
                    u = mu(o)
                G.append(g + GAMMA**TAIL * r / (1 - GAMMA))
            with torch.no_grad():
                q = m.critic.q1_forward(torch.as_tensor(np.stack([s, s])), torch.as_tensor(np.stack(U), dtype=torch.float32)).numpy().ravel()
            rows.append(dict(tag=run.parents[2].name.split("badpih12_")[1], axis=ax, z=p[2], err=abs(p[i]), u=mu(s)[i] * sign,
                             true=cfg.get("reward_scale", 1.0) * (G[0] - G[1]) / (2 * D), critic=(q[0] - q[1]) / (2 * D), c=cfg["action_l2"]))
    return rows


def main():
    runs = [r for t in sys.argv[1:] for r in sorted(Path(f"runs/tune/sawyer_v2_r0_badpih12_{t}/rot_0.0/residual").glob("seed_*"))]
    with Pool(30) as pool:
        d = pd.DataFrame(sum(pool.imap_unordered(job, [(r, e) for r in runs for e in range(30)]), []))
    d["zone"] = pd.cut(d.z, [-50, 10, 45, 300], labels=["at the bottom", "in the gap", "above"])
    d["u_true"], d["u_critic"] = 1.5 * d.true / d.c, 1.5 * d.critic / d.c
    g = lambda x: pd.Series(dict(n=len(x), err_mm=x.err.median(), true_slope=x.true.median(), critic_slope=x.critic.median(),  # noqa: E731
                                 toward_better=(x.true > 0).mean(), critic_toward=(x.critic > 0).mean(),
                                 u_true=x.u_true.median(), u_critic=x.u_critic.median(), u_actor=x.u.median()))
    pd.set_option("display.width", 200)
    print(d.groupby(["tag", "axis", "zone"], observed=True).apply(g, include_groups=False).round(3).to_string())


if __name__ == "__main__":
    main()
