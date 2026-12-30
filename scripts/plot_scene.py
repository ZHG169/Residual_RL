"""Annotated screenshots of the task for the report (test 37: gap 2 mm, P gain 0.3).

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/plot_scene.py   # -> figures/report_scene.png, report_jam.png

Front view (camera along +y), so positions in the picture are x and z in mm from the goal.
report_scene: (a) a start state  (b) how a standing block can tip: the angles are set by hand, not a rollout
report_jam: (a), (b) last step of pi_H and of Residual RL (seed 0, 200K) from the same start
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib import font_manager
from stable_baselines3 import TD3

from residual_rl.make_env import hand_kwargs, make_env

RUN = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0/residual/seed_0")
START = 50_001  # a start pi_H fails on
SIZE, MID, SPAN = 900, 45, 260  # pixels; height of the picture centre above the goal [mm]; picture height [mm]
DIST = 4.0  # camera far away with a narrow lens, so there is almost no perspective [m]
DEMO = 15.0  # tilt shown in (b) [deg]
INK, RED = "#111111", "#c0392b"
BOX = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)


def shot(env):
    e = env.unwrapped
    m = e.model
    m.vis.global_.offwidth = m.vis.global_.offheight = SIZE
    m.vis.global_.fovy = np.degrees(2 * np.arctan(SPAN / 2000 / DIST))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = e.goal + [0, 0, MID / 1000]
    cam.distance, cam.azimuth, cam.elevation = DIST, 90, 0
    r = mujoco.Renderer(m, SIZE, SIZE)
    r.update_scene(e.data, cam)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    img = r.render().copy()
    img[(img == 0).all(-1)] = 255  # empty background
    r.close()
    return img


def rollout(env, policy):
    obs, _ = env.reset(seed=START)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        done = term or trunc
    x, y, z = 1000 * (env.unwrapped.ee_pos() - env.unwrapped.goal)
    tilt = np.degrees(max(map(abs, env.unwrapped.block_tilts())))
    print(f"success={info['is_success']} x={x:.2f} y={y:.2f} z={z:.2f} mm tilt={tilt:.2f} deg")
    # bottom right corner of the held block
    rot = env.unwrapped.data.body("held_block").xmat.reshape(3, 3)
    half = 1000 * env.unwrapped.model.geom("held_block").size
    corner = np.array([x, y, z]) + rot @ [half[0], 0, -half[2]]
    print("corner", corner.round(1))
    return shot(env), corner


def panel(ax, img, tag, top=155):
    h = SPAN / 2
    ax.imshow(img, extent=(-h, h, MID - h, MID + h))
    ax.set(xticks=[], yticks=[], xlim=(-95, 95), ylim=(-62, top))
    ax.set_xlabel(tag, fontsize=10)


def arrow(ax, a, b, style="-|>", color=INK, rad=0.0, lw=1.6):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=14,
                                          connectionstyle=f"arc3,rad={rad}"))


def label(ax, x, y, t, color=INK, **k):
    ax.text(x, y, t, color=color, bbox=BOX, ha=k.pop("ha", "center"), va="center", **k)


def main():
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
    plt.rcParams.update({"font.family": ["Noto Serif CJK JP"], "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 9})
    cfg = json.loads((RUN / "config.json").read_text())
    env = make_env(residual=True, tilt_penalty=cfg["tilt_penalty"], hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"],
                   scene=cfg["scene"], **hand_kwargs(cfg))
    e = env.unwrapped
    model = TD3.load(RUN / "checkpoints/model_200000_steps.zip", device="cpu")

    env.reset(seed=START)
    start = shot(env)
    x0 = 1000 * (e.ee_pos() - e.goal)[0]
    for (adr, _), i in zip(e._blocks.values(), (0, 1)):  # left block about its left edge, right block about its right edge
        e.data.qpos[adr + i] = np.radians(DEMO) * (-1, 1)[i]
    mujoco.mj_forward(e.model, e.data)
    tipped = shot(env)
    fail, corner = rollout(env, lambda o: np.zeros(3, np.float32))
    good, _ = rollout(env, lambda o: model.predict(o, deterministic=True)[0])

    gap = 1000 * cfg["block_gap"]
    w = 1000 * e.scene["width"]  # width of every block
    edge = w / 2 + gap  # the entrance is x = -edge ... edge

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 3.8))
    panel(a, start, "(a)")
    label(a, x0 - w / 2 - 4, 125, "手上積木", ha="right")
    label(a, -edge - w / 2, 20, "左側\n積木")
    label(a, edge + w / 2, 20, "右側\n積木")
    label(a, 0, 18, "目標")
    arrow(a, (-edge, -20), (edge, -20), "<|-|>", RED)
    label(a, 0, -33, f"{2 * edge:.1f} mm", RED)
    arrow(a, (-84, 95), (-60, 95))
    arrow(a, (-84, 95), (-84, 119))
    a.text(-57, 95, "$x$", va="center")
    a.text(-84, 122, "$z$", ha="center")
    a.text(-84, 95, "$\\otimes$", ha="center", va="center", bbox=dict(BOX, alpha=1, pad=0))
    a.text(-80, 83, "$y$", va="center")

    panel(b, tipped, "(b)")
    for side, name in ((-1, "l"), (1, "r")):
        x = side * (edge + w)  # the bottom edge it turns about
        b.plot([x, x], [-45, 72], color=INK, ls="--", lw=1.0)
        b.plot(x, -45, "o", color=RED, ms=6, zorder=5)
        arrow(b, (x, -45 + 112), (x + side * 112 * np.sin(np.radians(DEMO)), -45 + 112 * np.cos(np.radians(DEMO))), color=RED,
              rad=-side * 0.13)
        label(b, side * 66, 80, f"$\\theta_{name}$", RED, fontsize=11)
    fig.tight_layout(w_pad=1)
    fig.savefig("figures/report_scene.png", dpi=300)

    fig, (c, d) = plt.subplots(1, 2, figsize=(6.2, 3.8))
    panel(c, fail, "(a)")
    panel(d, good, "(b)")
    c.axvline(edge, color=INK, ls="--", lw=1.0)
    c.plot(corner[0], corner[2], "o", mfc="none", mec=RED, ms=13, mew=1.6)
    label(c, 56, corner[2] + 18, "超出約 1 mm", RED)
    arrow(c, (-55, 112), (-55, 86))
    label(c, -55, 121, "下壓")
    fig.tight_layout(w_pad=1)
    fig.savefig("figures/report_jam.png", dpi=300)


if __name__ == "__main__":
    main()
