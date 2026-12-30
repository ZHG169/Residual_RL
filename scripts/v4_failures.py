"""What do the final policies of test 30 do (scene v4, lambda 1)?  One line per seed, then a trace of chosen ones.

    PYTHONPATH=.:scripts .venv/bin/python scripts/v4_failures.py > runs/diagnostics/v4_failures.txt
"""

import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import TD3

from diagnose_critic import mc_returns
from eval_checkpoints import hand_kwargs
from residual_rl.make_env import make_env

R = Path("runs/tune/sawyer_v4_r0_gap1_n0_lam1/rot_0.0")
TRACE = [("residual", 0), ("residual", 6), ("residual", 7), ("rl", 3), ("rl", 1)]
np.set_printoptions(precision=1, suppress=True)


def roll(method, s, seed=50_000):
    d = R / method / f"seed_{s}"
    c = json.loads((d / "config.json").read_text())
    env = make_env(residual=method == "residual", block_rotation_range=0.0, tilt_penalty=c["tilt_penalty"], hand_max_speed=c["hand_max_speed"],
                   robot=c["robot"], scene=c["scene"], **hand_kwargs(c))
    e, m = env.unwrapped, TD3.load(d / "model.zip", device="cpu")
    o, _ = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        a = m.predict(o, deterministic=True)[0]
        with torch.no_grad():
            q = float(m.critic.q1_forward(torch.as_tensor(o)[None], torch.as_tensor(a)[None]))
        o, r, te, tr, i = env.step(a)
        done = te or tr
        blocks = [1000 * (e.data.body(n).xpos - e.model.body(n).pos) for n in ("left_block", "right_block")]
        rows.append([*(1000 * (e.ee_pos() - e.goal)), *a, np.degrees(i["tilt_left"]), np.degrees(i["tilt_right"]), *blocks[0], *blocks[1], q, r])
    x = np.array(rows)
    return x, i["is_success"], mc_returns(x[:, -1], c.get("gamma", 0.99))


for method in ("residual", "rl"):
    for s in range(10):
        x, ok, g = roll(method, s)
        print(f"{method:>8} {s} success {int(ok)} end xyz-goal[mm] {x[-1, :3]} tilt end {x[-1, 6:8]} max|tilt| {np.abs(x[:, 6:8]).max():.0f} "
              f"saturated {(np.abs(x[:, 3:6]) > 0.95).mean():.2f} Q0 {x[0, -2]:.1f} true G0 {g[0]:.1f} return {x[:, -1].sum():.1f}", flush=True)
for method, s in TRACE:
    x, _, g = roll(method, s)
    print(f"\n{method} {s}\nstep  hand-goal x y z[mm] | action | tilt l r[deg] | left block dxyz[mm] | right block dxyz[mm] | Q | G")
    for t in list(range(0, 40, 4)) + [50, 70, 99]:
        r = x[t]
        print(t, r[:3], "|", r[3:6], "|", r[6:8], "|", r[8:11], "|", r[11:14], "|", f"{r[14]:.1f} | {g[t]:.1f}")
