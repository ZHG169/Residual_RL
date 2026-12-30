"""Try to move a standing block out of place: random hard forces on it, and random or adversarial hands (scenes v4, v5).

    PYTHONPATH=.:scripts .venv/bin/python scripts/abuse_check.py > runs/diagnostics/abuse_check.txt

Reported: how far the bottom edge that moved least got from its start, x-z [mm] and y [mm], and the largest tilt [deg].
"""

import numpy as np
from stable_baselines3 import TD3

from scene_check import build


def edges(e):
    return np.array([[e.data.body(n).xpos + e.data.body(n).xmat.reshape(3, 3) @ [x, 0, -0.05] for x in (-0.0143, 0.0143)]
                     for n in ("left_block", "right_block")])


def moved(e, e0):
    d = edges(e) - e0
    return np.array([1000 * np.linalg.norm(d[:, :, [0, 2]], axis=2).min(1).max(), 1000 * np.abs(d[:, :, 1]).max(),
                     np.degrees(np.abs(e.block_tilts()).max())])


for scene in ("v4", "v5"):
    env = build(scene, 0.001, residual=False)
    e = env.unwrapped
    rng, peak = np.random.default_rng(0), np.zeros(3)
    for ep in range(20):  # 10 N in a random direction (upwards too) on both blocks, changing every 0.1 s
        env.reset(seed=ep)
        e0 = edges(e)
        for k in range(40):
            f = [10 * v / np.linalg.norm(v) for v in rng.normal(size=(2, 3))]
            for _ in range(50):
                for n, fi in zip(("left_block", "right_block"), f):
                    e.data.xfrc_applied[e.model.body(n).id, :3] = fi
                e._physics_step()
            peak = np.maximum(peak, moved(e, e0))
        e.data.xfrc_applied[:] = 0
    print(scene, "10 N random force      :", peak.round(2), flush=True)
    peak[:] = 0
    for ep in range(30):  # the hand moves at random, drawn towards the blocks
        env.reset(seed=ep)
        e0, done = edges(e), False
        while not done:
            if e._steps % 10 == 0:
                a = np.clip(rng.normal(size=3) + [0, 0, -0.7], -1, 1)
            _, _, te, tr, _ = env.step(a)
            done = te or tr
            peak = np.maximum(peak, moved(e, e0))
    print(scene, "random hand            :", peak.round(2), flush=True)
    for m, s in (("residual", 0), ("rl", 1), ("rl", 6), ("rl", 8)):  # test 30 policies that dislodged a block
        env = build(scene, 0.001, residual=m == "residual")
        e, peak = env.unwrapped, np.zeros(3)
        model = TD3.load(f"runs/tune/sawyer_v4_r0_gap1_n0_lam1/rot_0.0/{m}/seed_{s}/model.zip", device="cpu")
        for ep in range(10):
            o, _ = env.reset(seed=50_000 + ep)
            e0, done = edges(e), False
            while not done:
                o, _, te, tr, _ = env.step(model.predict(o, deterministic=True)[0])
                done = te or tr
                peak = np.maximum(peak, moved(e, e0))
        print(f"{scene} test 30 {m:>8} seed {s}:", peak.round(2), flush=True)
    env = build(scene, 0.001)
    ok = []
    for ep in range(100):
        env.reset(seed=50_000 + ep)
        done, ret, tilt = False, 0.0, 0.0
        while not done:
            _, rew, te, tr, i = env.step(np.zeros(3))
            done, ret, tilt = te or tr, ret + rew, max(tilt, abs(i["tilt_left"]), abs(i["tilt_right"]))
        ok.append((i["is_success"], ret, np.degrees(tilt)))
    ok = np.array(ok, float)
    print(f"{scene} pi_H 100 episodes: success {ok[:, 0].mean():.2f} return {ok[:, 1].mean():.3f} max tilt {ok[:, 2].max():.2f}", flush=True)
