"""Test 37, 200K models: held-block trajectories of every seed (Residual, Only RL) and pi_H on the 100 evaluation starts,
plus one video per seed (its failures first, filled up with start 50001).

Run from repro/ with MUJOCO_GL=egl PYTHONPATH=.:scripts.  argv: out_dir
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

RUNS = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0")
STARTS = range(50000, 50100)
W, H = 480, 360
FONT = ImageFont.load_default(size=18)
OUT = Path(sys.argv[1])


def setup(method, seed):
    cfg = json.loads((RUNS / ("residual" if method == "hand" else method) / f"seed_{seed}" / "config.json").read_text())
    env = make_env(residual=method != "rl", block_rotation_range=0.0, tilt_penalty=cfg["tilt_penalty"], robot=cfg["robot"],
                   scene=cfg["scene"], hand_max_speed=cfg["hand_max_speed"], **hand_kwargs(cfg))
    if method == "hand":
        return env, lambda o: np.zeros(3, np.float32)
    m = TD3.load(RUNS / method / f"seed_{seed}" / "model.zip", device="cpu")
    return env, lambda o: m.predict(o, deterministic=True)[0]


def episode(env, pol, start, renderer=None):
    e = env.unwrapped
    o, _ = env.reset(seed=start)
    P, frames, tilt, done = [], [], 0.0, False
    P.append(((e.ee_pos() - e._goal) * 1000).round(1).tolist())
    while not done:
        o, r, term, trunc, info = env.step(pol(o))
        done = term or trunc
        P.append(((e.ee_pos() - e._goal) * 1000).round(1).tolist())
        tilt = max(tilt, abs(info["tilt_left"]), abs(info["tilt_right"]))
        if renderer is not None:
            look = e._goal + [0, 0, 0.04]
            frames.append(np.vstack([view(renderer, e, look, 0.42, 90, -8), view(renderer, e, [-0.15, -0.05, 0.3], 1.6, 120, -15)]))
    return dict(p=P, ok=bool(info["is_success"]), tilt=round(float(np.degrees(tilt)), 2), dist=round(info["dist"] * 1000, 1)), frames


def view(renderer, e, lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    renderer.update_scene(e.data, cam)
    return renderer.render()


def caption(img, top, bottom):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 50), fill=(20, 20, 20))
    d.text((8, 4), top, font=FONT, fill=(255, 255, 255))
    d.text((8, 26), bottom, font=FONT, fill=(255, 214, 90))
    return np.asarray(im)


def trajectories(job):
    method, seed = job
    env, pol = setup(method, seed)
    return method, seed, [episode(env, pol, s)[0] for s in STARTS]


def video(job):
    method, seed, picks, expect = job
    env, pol = setup(method, seed)
    r = mujoco.Renderer(env.unwrapped.model, H, W)
    name = {"hand": "pi_H", "residual": f"Residual seed {seed}", "rl": f"Only RL seed {seed}"}[method]
    out, check = [], []
    for start in picks:
        ep, frames = episode(env, pol, start, r)
        check.append(ep["p"][-1] == expect[start])
        end = ("SUCCESS" if ep["ok"] else "FAIL") + f"  start {start}"
        out += [caption(f, name, f"start {start}  step {i + 1}") for i, f in enumerate(frames)]
        out += [caption(frames[-1], name, end)] * 25
    r.close()
    path = OUT / "media" / f"{method}_{seed}.mp4"
    with imageio.get_writer(path, fps=25, codec="libx264", pixelformat="yuv420p", ffmpeg_params=["-crf", "30", "-movflags", "+faststart"]) as v:
        for f in out:
            v.append_data(f)
    return method, seed, picks, all(check)


if __name__ == "__main__":
    (OUT / "media").mkdir(parents=True, exist_ok=True)
    jobs = [("hand", 0)] + [(m, s) for m in ("residual", "rl") for s in range(10)]
    with Pool(21) as p:
        res = p.map(trajectories, jobs, chunksize=1)
    data = {}
    vjobs = []
    for method, seed, eps in res:
        key = "hand" if method == "hand" else f"{method}_{seed}"
        data[key] = eps
        fails = [s for s, e in zip(STARTS, eps) if not e["ok"]]
        picks = fails[:3] if fails else []
        if len(picks) < 3 and 50001 not in picks:
            picks.append(50001)
        if not fails:
            picks.append(50000)
        vjobs.append((method, seed, picks[:3], {s: e["p"][-1] for s, e in zip(STARTS, eps)}))
        print(key, "success", sum(e["ok"] for e in eps), "fails", fails[:12])
    with Pool(21) as p:
        for method, seed, picks, same in p.map(video, vjobs, chunksize=1):
            print("video", method, seed, picks, "matches trajectory run" if same else "MISMATCH")
            data.setdefault("_videos", {})["hand" if method == "hand" else f"{method}_{seed}"] = picks
    (OUT / "all_traj.json").write_text(json.dumps(data, separators=(",", ":")))
