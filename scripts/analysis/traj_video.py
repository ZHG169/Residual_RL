"""Test 37: trajectories (x-z, mm from the goal) + per-start comparison videos for pi_H / Residual / Only RL.

Run from repro/ with MUJOCO_GL=egl PYTHONPATH=.:scripts.  argv: out_dir start [start ...]
"""
import json
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
from stable_baselines3 import TD3

from record_compare import caption, view, W, H
from residual_rl.make_env import hand_kwargs, make_env
from residual_rl.wrappers import ResidualWrapper

RUNS = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0")
COLUMNS = [("hand", "residual", 3, "Hand-engineered (pi_H)"), ("residual", "residual", 3, "Residual RL (seed 3)"),
           ("rl", "rl", 7, "Only RL (seed 7)")]


def hull(p):
    p = sorted(map(tuple, p))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return lo[:-1] + hi[:-1]


def outline(e, geom):
    """x-z outline of a geom in mm relative to the goal."""
    m, d = e.model, e.data
    g = m.geom(geom).id
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    else:
        s = m.geom_size[g]
        v = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
    w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
    xz = (w - e._goal)[:, [0, 2]] * 1000
    return [[round(a, 2), round(b, 2)] for a, b in hull(xz)]


def make(method, seed):
    run = RUNS / method / f"seed_{seed}"
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=method == "residual", block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    return env, TD3.load(run / "model.zip", device="cpu")


def episode(kind, env, model, start, renderer):
    e = env.unwrapped
    w = env
    while w is not None and not isinstance(w, ResidualWrapper):
        w = getattr(w, "env", None)
    obs, _ = env.reset(seed=start)
    steps, frames, done = [], [], False

    def snap(extra):
        held = (e.data.site_xpos[e._sid["held_block"]] - e._goal) * 1000
        steps.append(dict(p=[round(float(held[0]), 2), round(float(held[1]), 2), round(float(held[2]), 2)],
                          L=outline(e, "left_block"), R=outline(e, "right_block"), B=outline(e, "held_block"), **extra))

    while not done:
        if kind == "hand":
            a = np.zeros(3, np.float32)
        else:
            a = model.predict(obs, deterministic=True)[0]
        extra = {}
        if w is not None:
            h = w.controller(w._obs)
            extra["h"] = [round(float(x), 3) for x in h]
            if kind == "residual":
                extra["t"] = [round(float(x), 3) for x in a]
        else:
            extra["a"] = [round(float(x), 3) for x in a]
        snap(extra)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        steps[-1]["r"] = round(float(r), 4)
        if renderer is not None:
            frames.append(np.vstack([view(renderer, e, e._goal + [0, 0, 0.04], 0.45, 90, -20),
                                     view(renderer, e, [-0.15, -0.05, 0.3], 1.6, 120, -15)]))
    snap({})  # final state
    return steps, bool(info["is_success"]), frames


def main():
    out = Path(sys.argv[1])
    starts = [int(s) for s in sys.argv[2:]]
    envs = {k: make(m, s) for k, m, s, _ in COLUMNS}
    data = {}
    for start in starts:
        cols, data[start] = [], {}
        for kind, _, _, title in COLUMNS:
            env, model = envs[kind]
            renderer = mujoco.Renderer(env.unwrapped.model, H, W)
            steps, ok, frames = episode(kind, env, model, start, renderer)
            renderer.close()
            data[start][kind] = dict(success=ok, steps=steps)
            text = ("SUCCESS" if ok else "FAIL") + f"  start {start}"
            cols.append([caption(f, title, f"step {i}" if i < len(frames) else text) for i, f in enumerate(frames)]
                        + [caption(frames[-1], title, text)] * 25)
            print(start, kind, ok, len(steps))
        with imageio.get_writer(out / f"traj_{start}.mp4", fps=25, codec="libx264", pixelformat="yuv420p",
                                ffmpeg_params=["-crf", "30", "-movflags", "+faststart"]) as v:
            for row in zip(*cols):
                v.append_data(np.hstack(row))
    (out / "traj.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main()
