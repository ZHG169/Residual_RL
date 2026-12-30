"""pi_H alone on the floating hand and on the Sawyer arm: success, and how the hand and blocks behave on the way.

    PYTHONPATH=. uv run python scripts/eval_robot.py --out runs/diagnostics/robot_pih.csv

A success only looks at the final state, so the peak hand rotation and block tilt of each episode are saved too.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from residual_rl.make_env import make_env


def run(job):
    robot, rot, speed, episodes, scene, aim, tol, gap, gain, mode = job
    env = make_env(residual=True, robot=robot, block_rotation_range=rot, hand_max_speed=speed, scene=scene,
                   hand_aim_error=aim, hand_xy_tol=tol, block_gap=gap, hand_gain=gain, target_mode=mode)
    e, rows = env.unwrapped, []
    for seed in range(50_000, 50_000 + episodes):
        env.reset(seed=seed)
        done, ret, hand, tilt, force, move = False, 0.0, 0.0, 0.0, 0.0, 0.0
        while not done:
            _, r, term, trunc, info = env.step(np.zeros(3))
            done = term or trunc
            ret += r
            hand = max(hand, np.degrees(info["hand_rot"]))
            tilt = max(tilt, np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"]))))
            move = max(move, info["move_left"], info["move_right"])
            force = max(force, np.linalg.norm(e.data.sensordata[e._fsensor : e._fsensor + 3]))
        rows.append(dict(robot=robot, rot=rot, speed=speed, seed=seed, success=info["is_success"], ret=ret,
                         peak_hand_deg=hand, peak_tilt_deg=tilt, peak_force=force,
                         move=max(info["move_left"], info["move_right"]), peak_move=1000 * move))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/diagnostics/robot_pih.csv")
    p.add_argument("--rotations", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    p.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--robots", nargs="+", default=["floating", "sawyer"])
    p.add_argument("--scene", default="v1")
    p.add_argument("--aim-error", type=float, default=0.0)
    p.add_argument("--xy-tol", type=float, default=0.003)
    p.add_argument("--gap", type=float, default=0.003)
    p.add_argument("--gain", type=float, default=0.5)
    p.add_argument("--target-mode", choices=["accumulate", "hand"], default="accumulate")
    a = p.parse_args()
    jobs = [(b, r, v, a.episodes, a.scene, a.aim_error, a.xy_tol, a.gap, a.gain, a.target_mode) for b in a.robots for v in a.speeds for r in a.rotations]
    with Pool(len(jobs)) as pool:
        df = pd.DataFrame([x for rows in pool.map(run, jobs, chunksize=1) for x in rows])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    df["clean"] = df.success & (df.peak_hand_deg <= 2)
    print(df.groupby(["robot", "speed", "rot"])[["success", "clean", "ret"]].mean().round(2).to_string())
    print("\nmedians")
    print(df.groupby(["robot", "speed", "rot", "success"])[["peak_hand_deg", "peak_tilt_deg", "peak_force", "move"]]
          .median().round(3).to_string())


if __name__ == "__main__":
    main()
