"""pi_H alone at different speed limits and block rotations -> runs/hand_speed.csv

Tests whether pi_H fails at large rotations because it moves too fast (1 cm/step) into the blocks.

    uv run python scripts/eval_hand_speed.py --episodes 100
"""

import argparse
import csv

import numpy as np

from residual_rl.controllers import HandEngineeredController
from residual_rl.make_env import make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--speeds", type=float, nargs="+", default=[1.0, 0.5, 0.3, 0.2, 0.1])
    p.add_argument("--rotations", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.25, 0.3])
    a = p.parse_args()

    with open("runs/hand_speed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["max_speed", "rotation", "success", "dist_cm", "tilt", "move_cm", "steps_to_1cm", "return"])
        for v in a.speeds:
            for r in a.rotations:
                env = make_env(residual=False, block_rotation_range=r)
                ctrl = HandEngineeredController(action_scale=env.unwrapped.action_scale, max_speed=v)
                res = []
                for ep in range(a.episodes):
                    obs, _ = env.reset(seed=10_000 + ep)
                    ret, reached, done, t = 0.0, np.nan, False, 0
                    while not done:
                        obs, rew, term, trunc, info = env.step(ctrl(obs))
                        ret += rew
                        t += 1
                        if np.isnan(reached) and info["dist"] < 0.01:
                            reached = t
                        done = term or trunc
                    res.append((info["is_success"], info["dist"] * 100,
                                max(abs(info["tilt_left"]), abs(info["tilt_right"])),
                                max(info["move_left"], info["move_right"]) * 100, reached, ret))
                m = np.nanmean(np.array(res, float), axis=0)
                w.writerow([v, r, *np.round(m, 4)])
                print(f"speed {v:.1f} cm/step  r={r:.2f}: success {m[0]:.2f}  dist {m[1]:.1f}cm  tilt {m[2]:.2f}  "
                      f"move {m[3]:.1f}cm  steps to <1cm {m[4]:.0f}", flush=True)
    print("saved runs/hand_speed.csv")


if __name__ == "__main__":
    main()
