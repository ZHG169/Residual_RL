"""Do rails around the base (v4) or hinges (v5) turn pushing into tilting?  No training: the hand descends with a constant x offset.

    PYTHONPATH=.:scripts .venv/bin/python scripts/no_slide_check.py > runs/diagnostics/no_slide_check.txt

Columns: final success (old rule), peak slide of the bottom edge that moved least [mm] (0 for pure tipping), peak tilt [deg], distance part of the return, sum of tilts [rad],
return for lambda 0.1 and 1.
"""

import numpy as np

from scene_check import build, force_test


def edges(e):
    """Left and right bottom edge of each standing block in x and z [m]."""
    return np.array([[(e.data.body(n).xpos + e.data.body(n).xmat.reshape(3, 3) @ [x, 0, -0.05])[[0, 2]] for x in (-0.0143, 0.0143)]
                     for n in ("left_block", "right_block")])


for scene in ("v3", "v4", "v5"):
    print(f"\n{scene}")
    env = build(scene, 0.001)
    print("  force on the block:", ", ".join(f"{100 * h:.0f} cm {force_test(env, h)}" for h in (0.01, 0.02, 0.04, 0.06, 0.08)))
    for gap in (0.001, 0.003):
        for off in ("pi_H", -0.008, -0.004, -0.002, 0.002, 0.004, 0.008):
            env = build(scene, gap, residual=off == "pi_H")
            e, rows = env.unwrapped, []
            for seed in range(50_000, 50_010):
                env.reset(seed=seed)
                done, dist, tilt, slide, peak, e0 = False, 0.0, 0.0, 0.0, 0.0, edges(e)
                while not done:
                    act = np.zeros(3)
                    if off != "pi_H":
                        err = e.goal + [off, 0, 0] - e.ee_pos()
                        if np.linalg.norm(err[:2]) > 0.002 and err[2] < -0.10:
                            err[2] = 0
                        act = np.clip(err / e.action_scale, -0.5, 0.5)
                    _, _, term, trunc, i = env.step(act)
                    done = term or trunc
                    dist -= i["dist"]
                    tilt += abs(i["tilt_left"]) + abs(i["tilt_right"])
                    peak = max(peak, np.degrees(max(abs(i["tilt_left"]), abs(i["tilt_right"]))))
                    slide = max(slide, 1000 * np.linalg.norm(edges(e) - e0, axis=2).min(1).max())
                rows.append((i["is_success"], slide, peak, dist, tilt, dist - 0.1 * tilt, dist - tilt))
            x = np.mean(np.array(rows, float), 0)
            name = off if off == "pi_H" else f"{1000 * off:+.0f} mm"
            print(f"  gap {1000 * gap:.0f} mm {name:>6}: " + " ".join(f"{v:8.2f}" for v in x), flush=True)
