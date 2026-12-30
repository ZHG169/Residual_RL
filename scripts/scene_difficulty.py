"""Which scene setting makes test 10 (straight blocks, accurate pi_H) so easy?  No training: change gap and friction only.

    PYTHONPATH=.:scripts uv run python scripts/scene_difficulty.py

pi_H, pi_H + exploration noise 0.1, Residual before training (random init) and the policies of test 10 at 200K (trained with gap 3 mm).
"""
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
from stable_baselines3 import TD3
from residual_rl.make_env import make_env

R = Path("runs/tune/sawyer_v2_r0_l2_1.0_lr3e-4_v0.5_rinit/rot_0.0")
GAPS, MUS = (3.0, 2.0, 1.5, 1.0, 0.5), (0.3, 0.6)


def job(a):
    gap, mu, who, s = a; torch.set_num_threads(1)
    env = make_env(residual=who != "Only RL 200K", block_rotation_range=0.0, tilt_penalty=.1, hand_max_speed=.5, robot="sawyer", scene="v2")
    e = env.unwrapped; e.model.geom_friction[:, 0] = mu
    for n, sg in (("left_block", -1), ("right_block", 1)): e._blocks[n][1][0] = sg * (0.04 + gap / 1000)
    rng = np.random.default_rng(s); f = lambda o: np.zeros(3, np.float32)
    if who == "pi_H + noise 0.1": f = lambda o: rng.normal(0, .1, 3).astype(np.float32)
    if who == "Residual untrained":
        m = TD3("MlpPolicy", env, seed=1000 + s, policy_kwargs=dict(net_arch=[400, 300]), device="cpu", buffer_size=10); f = lambda o: m.predict(o, deterministic=True)[0]
    if "200K" in who:
        m = TD3.load(R / ("rl" if "Only" in who else "residual") / f"seed_{s}" / "checkpoints/model_200000_steps.zip", device="cpu"); f = lambda o: m.predict(o, deterministic=True)[0]
    out = []
    for ep in range(10):
        o, _ = env.reset(seed=180000 + 100 * s + ep); mv = ti = 0.
        for _ in range(100):
            o, r, _, _, i = env.step(f(o)); mv = max(mv, i["move_left"], i["move_right"]); ti = max(ti, abs(i["tilt_left"]), abs(i["tilt_right"]))
        out.append(dict(gap=gap, mu=mu, who=who, s=s, ok=float(i["is_success"]), still=float(i["is_success"] and mv < .001 and ti < np.radians(1)), high=float(o[11] * .1 > .03) if False else float(e.ee_pos()[2] - e.goal[2] > .03), tipped=float(ti > .1), move=mv * 1000))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    W = {"pi_H": 10, "pi_H + noise 0.1": 10, "Residual untrained": 20, "Residual 200K": 10, "Only RL 200K": 10}
    with Pool(28) as P: d = pd.DataFrame(sum(P.map(job, [(g, m, w, s) for g, m in product(GAPS, MUS) for w, n in W.items() for s in range(n)], chunksize=1), []))
    for k, t in (("ok", "success (current rule)"), ("still", "success and blocks never moved > 1 mm / tilted > 1 deg"), ("high", "ends > 3 cm above the goal"), ("tipped", "a block was tilted > 0.1 rad"), ("move", "largest block movement, mean [mm]")):
        print("\n" + t); print(d.pivot_table(index=["mu", "gap"], columns="who", values=k).sort_index(ascending=[True, False])[list(W)].round(2).to_string())
