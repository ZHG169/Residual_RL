"""Sanity check: hand-engineered controller alone under block rotation / control noise.

    uv run python scripts/test_controller.py --episodes 20 --video videos/hand.mp4
"""

import argparse

import numpy as np

from residual_rl.make_env import make_env


def rollout(env, episodes, seed=0, frames=None):
    succ, rets = [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
            ret += r
            done = term or trunc
            if frames is not None and ep == 0:
                frames.append(env.render())
        succ.append(info["is_success"])
        rets.append(ret)
    return float(np.mean(succ)), float(np.mean(rets)), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--video", default=None)
    a = p.parse_args()

    # residual=True with a zero residual == hand-engineered controller only
    print("block rotation r | success | avg return | last-episode info")
    for r in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
        env = make_env(residual=True, block_rotation_range=r, render_mode="rgb_array")
        frames = [] if (a.video and r in (0.0, 0.3)) else None
        s, ret, info = rollout(env, a.episodes, frames=frames)
        print(f"  {r:4.2f}  | {s:5.2f} | {ret:8.2f} | dist={info['dist']:.3f} "
              f"tilt=({info['tilt_left']:+.2f},{info['tilt_right']:+.2f}) "
              f"move=({info['move_left']:.3f},{info['move_right']:.3f})")
        if frames:
            import imageio

            path = a.video.replace(".mp4", f"_r{r}.mp4")
            imageio.mimsave(path, frames, fps=env.unwrapped.metadata["render_fps"])
        env.close()

    print("\ncontrol noise sigma (mu=0) / bias mu (sigma=0.05)")
    for mu, sigma in [(0, 0.01), (0, 0.05), (0, 0.1), (0.05, 0.05), (0.1, 0.05), (0.2, 0.05)]:
        env = make_env(residual=True, noise_mu=mu, noise_sigma=sigma)
        s, ret, _ = rollout(env, a.episodes)
        print(f"  mu={mu:.2f} sigma={sigma:.2f} | success {s:.2f} | return {ret:.2f}")


if __name__ == "__main__":
    main()
