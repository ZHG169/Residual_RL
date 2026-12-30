"""Video of pi_H, Residual RL and Only RL side by side from the same start states (deterministic policies).

    MUJOCO_GL=egl PYTHONPATH=. uv run python scripts/record_compare.py --runs runs/tune/X/rot_0.3 \\
        --checkpoints runs/diagnostics/X.csv --out videos/x.mp4

To avoid showing a lucky seed, each method is shown by the seed with the median success at the last checkpoint.
Bottom row: the whole arm.  The caption tells how the episode ended and the peak hand rotation.
"""

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

W, H = 480, 360
FONT = ImageFont.load_default(size=20)


def view(renderer, env, lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    renderer.update_scene(env.data, cam)
    return renderer.render()


def rollout(env, policy, title, seed):
    e = env.unwrapped
    renderer = mujoco.Renderer(e.model, H, W)
    obs, _ = env.reset(seed=seed)
    frames, peak, done = [], 0.0, False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        peak = max(peak, np.degrees(info["hand_rot"]))
        img = np.vstack([view(renderer, e, e.goal + [0, 0, 0.04], 0.45, 90, -20),
                         view(renderer, e, [-0.15, -0.05, 0.3], 1.6, 120, -15)])
        frames.append((img, title, f"hand rotation peak {peak:.1f} deg"))
    renderer.close()
    end = ("SUCCESS" if info["is_success"] else "FAIL") + f", hand rotation peak {peak:.1f} deg"
    frames += [(frames[-1][0], title, end)] * 25  # hold the outcome for one second
    print(f"{title}: seed {seed}: {end}, dist {info['dist'] * 1000:.1f} mm")
    return frames


def caption(img, title, text):
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, W, 60), fill=(20, 20, 20))
    draw.text((10, 5), title, font=FONT, fill=(255, 255, 255))
    draw.text((10, 31), text, font=FONT, fill=(255, 214, 90))
    return np.asarray(im)


def median_seed(csv, method):
    df = pd.read_csv(csv)
    df = df[(df.method == method) & (df.step == df.step.max())].sort_values(["success", "seed"])
    row = df.iloc[(len(df) - 1) // 2]
    return int(row.seed), row.success


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--checkpoints", required=True, help="CSV of eval_checkpoints.py, used to pick the median seed")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=50_000)
    p.add_argument("--block-rotation", type=float, default=None, help="test on another r than the policies were trained on")
    p.add_argument("--residual-seed", type=int, default=None, help="show this residual seed instead of the median one")
    a = p.parse_args()

    columns = []
    for method, name in (("residual", "Residual RL"), ("rl", "Only RL")):
        seed, rate = median_seed(a.checkpoints, method)
        if method == "residual" and a.residual_seed is not None:
            df = pd.read_csv(a.checkpoints)
            seed = a.residual_seed
            rate = df[(df.method == method) & (df.step == df.step.max()) & (df.seed == seed)].success.iloc[0]
        run = Path(a.runs) / method / f"seed_{seed}"
        cfg = json.loads((run / "config.json").read_text())
        rot = cfg["block_rotation"] if a.block_rotation is None else a.block_rotation
        label = f"seed {seed}, {rate:.0%}" if rot == cfg["block_rotation"] else f"seed {seed}, r = {rot:g}"
        env = make_env(residual=method == "residual", robot=cfg.get("robot", "floating"), scene=cfg.get("scene", "v1"),
                       block_rotation_range=rot, hand_max_speed=cfg.get("hand_max_speed", 1.0), **hand_kwargs(cfg))
        model = TD3.load(run / "model.zip", device="cpu")
        if method == "residual":
            columns.append((env, lambda o: np.zeros(3, np.float32), "Hand-engineered"))
        columns.append((env, lambda o, m=model: m.predict(o, deterministic=True)[0], f"{name} ({label})"))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(a.out, fps=25) as video:
        for ep in range(a.episodes):
            parts = [rollout(env, policy, title, a.first_seed + ep) for env, policy, title in columns]
            for row in zip(*parts):
                video.append_data(np.hstack([caption(*f) for f in row]))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
