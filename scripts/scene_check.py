"""Compare scenes without training: does pi_H insert cleanly, and do the standing blocks topple or slide when pushed?

    MUJOCO_GL=egl PYTHONPATH=. uv run python scripts/scene_check.py

1. pi_H on the Sawyer arm.  strict = success and, over the whole episode, movement <= 1 mm and tilt <= 1 deg.
2. A slowly growing outward force on the right block at a given height: what happens first, 2 mm of sliding or 2 deg of tilt?
3. The hand descends with a constant x offset from the goal, as a badly aimed policy would.
"""

from pathlib import Path

import imageio
import mujoco
import numpy as np

from residual_rl.make_env import make_env

CASES = [("v2", 0.001), ("v2", 0.003), ("v3", 0.001), ("v3", 0.003), ("v3", 0.0065)]


def build(scene, gap, residual=True, **kw):
    return make_env(residual=residual, robot="sawyer", scene=scene, block_gap=gap, hand_max_speed=0.5,
                    tilt_penalty=0.1, block_rotation_range=0.0, **kw)


def rollout(env, seed, policy):
    e = env.unwrapped
    env.reset(seed=seed)
    done, ret, move, tilt = False, 0.0, 0.0, 0.0
    while not done:
        _, r, term, trunc, info = env.step(policy(e))
        done = term or trunc
        ret += r
        move = max(move, 1000 * info["move_left"], 1000 * info["move_right"])
        tilt = max(tilt, np.degrees(max(abs(info["tilt_left"]), abs(info["tilt_right"]))))
    return info["is_success"], info["is_success"] and move <= 1 and tilt <= 1, move, tilt, ret, 1000 * info["dist"]


def force_test(env, height):
    """Force [N] at which the right block gives way, and how."""
    e = env.unwrapped
    env.reset(seed=0)
    m, d = e.model, e.data
    b, geom = m.body("right_block").id, m.geom("right_block").id
    x0 = d.xpos[b][0]
    for i in range(20_000):
        f = np.array([i * 5e-4, 0.0, 0.0])  # 0.25 N/s
        point = np.array([d.geom_xpos[geom][0], 0.0, 0.02 + height])
        d.qfrc_applied[:] = 0
        mujoco.mj_applyFT(m, d, f, np.zeros(3), point, b, d.qfrc_applied)
        e._physics_step()
        tilt = np.degrees(abs(e.block_tilts()[1]))
        if tilt > 2:
            return f"topples {f[0]:.2f} N"
        base = d.xpos[b][0] - x0
        if base > 0.002:
            return f"slides {f[0]:.2f} N"
    return "holds"


def main():
    zero = lambda e: np.zeros(3)  # noqa: E731
    print("1. pi_H, 100 episodes\nscene gap[mm]  success strict  move[mm] tilt[deg] (max)  return  dist[mm]")
    for scene, gap in CASES:
        env = build(scene, gap)
        x = np.array([rollout(env, 50_000 + s, zero) for s in range(100)], float)
        print(f"{scene:>5} {1000 * gap:7.1f}  {x[:, 0].mean():7.2f} {x[:, 1].mean():6.2f}  {x[:, 2].max():8.2f} "
              f"{x[:, 3].max():9.2f}        {x[:, 4].mean():6.2f}  {x[:, 5].mean():8.2f}", flush=True)

    print("\n2. force on the right block at height h")
    heights = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08)
    for scene in ("v2", "v3"):
        env = build(scene, 0.003)
        m = env.unwrapped.model
        print(f"{scene} (mass {m.body('right_block').mass[0]:.3f} kg): "
              + ", ".join(f"{100 * h:.0f} cm {force_test(env, h)}" for h in heights), flush=True)

    print("\n3. descent with x offset, 5 episodes each: peak move[mm] / peak tilt[deg] / return / success")
    for scene, gap in CASES:
        env = build(scene, gap, residual=False)
        for off in (-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012):

            def aim(e, off=off):
                err = e.goal + [off, 0, 0] - e.ee_pos()
                if np.linalg.norm(err[:2]) > 0.002 and err[2] < -0.10:
                    err[2] = 0
                return np.clip(err / e.action_scale, -0.5, 0.5)

            x = np.array([rollout(env, 50_000 + s, aim) for s in range(5)], float).mean(0)
            print(f"{scene} gap {1000 * gap:.1f} offset {1000 * off:+5.0f} mm: {x[2]:5.1f} / {x[3]:5.1f} / {x[4]:6.2f} / {x[0]:.1f}",
                  flush=True)

    rows = []
    for scene, gap in (("v2", 0.001), ("v3", 0.003), ("v3", 0.0065)):
        env = build(scene, gap, render_mode="rgb_array")
        env.reset(seed=50_000)
        row = [env.render()]
        for t in range(1, 41):
            env.step(np.zeros(3))
            if t in (13, 40):
                row.append(env.render())
        rows.append(np.concatenate(row, axis=1))
    Path("figures").mkdir(exist_ok=True)
    imageio.imwrite("figures/scene_v2_v3.png", np.concatenate(rows, axis=0))
    print("\nsaved figures/scene_v2_v3.png (rows: v2 gap 1 mm, v3 gap 3 mm, v3 gap 6.5 mm)")


if __name__ == "__main__":
    main()
