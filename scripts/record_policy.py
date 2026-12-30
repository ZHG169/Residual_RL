"""Record videos of a trained Residual RL policy (deterministic), a few episodes back to back.

    MUJOCO_GL=egl uv run python scripts/record_policy.py --run runs/fig2/rot_0.25/residual/seed_4 --out videos/fig2_r0.25_s4.mp4
"""

import argparse
import json
from pathlib import Path

import imageio
import numpy as np
from stable_baselines3 import TD3

from residual_rl.make_env import make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="seed directory with config.json and model.zip")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=10_000, help="first eval seed (same as training evals)")
    a = p.parse_args()

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    model = TD3.load(run / "model.zip", device="cpu")
    env = make_env(residual=cfg["method"] == "residual", block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg.get("hand_max_speed", 1.0), robot=cfg.get("robot", "floating"), scene=cfg.get("scene", "v1"),
                   render_mode="rgb_array")
    frames = []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep)
        done, info, u_norm = False, {}, []
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            u_norm.append(np.linalg.norm(act))
            obs, _, term, trunc, info = env.step(act)
            frames.append(env.render())
            done = term or trunc
        print(f"ep {ep}: success={info['is_success']} dist={info['dist'] * 100:.1f}cm "
              f"tilt=({info['tilt_left']:.2f},{info['tilt_right']:.2f}) |u| mean={np.mean(u_norm):.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.out, frames, fps=env.unwrapped.metadata["render_fps"])
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
