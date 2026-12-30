"""Only RL seeds that stop inside the gap: critic score for going down vs what going down really earns (step 70 state)."""
import json, numpy as np, torch
from multiprocessing import Pool
from pathlib import Path
from stable_baselines3 import TD3
from residual_rl.make_env import hand_kwargs, make_env
RUNS = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0"); T0, G = 70, 0.99
def job(seed):
    torch.set_num_threads(1)
    c = json.loads((RUNS / "rl" / f"seed_{seed}" / "config.json").read_text())
    m = TD3.load(RUNS / "rl" / f"seed_{seed}" / "model.zip", device="cpu")
    def ep(override=None):
        env = make_env(residual=False, block_rotation_range=0.0, tilt_penalty=.1, robot="sawyer", scene="v5", hand_max_speed=.5, **hand_kwargs(c))
        o, _ = env.reset(seed=50000); R = []; O = None
        for t in range(100):
            a = m.predict(o, deterministic=True)[0]
            if t == T0: O = o.copy(); A = a.copy()
            if override and t >= T0: a = override(t - T0, a)
            o, r, *_, i = env.step(np.asarray(a, np.float32)); R.append(r)
        return O, A, float((G ** np.arange(100 - T0) * np.array(R[T0:])).sum()), i["is_success"], R[-1]
    O, A, g_stay, ok0, r_end = ep()
    s = torch.as_tensor(O)[None]
    with torch.no_grad():
        q = {z: m.critic.q1_forward(s, torch.as_tensor(np.array([A[0], A[1], z], np.float32))[None]).item() for z in (-1.0, -0.5, A[2], 0.5)}
    down = {k: ep(lambda j, a, k=k: np.array([a[0], a[1], -1.0]) if j < k else a)[2:4] for k in (3, 6)}
    return seed, A.round(3), r_end, q, g_stay, down
if __name__ == "__main__":
    with Pool(4) as p:
        for seed, A, r_end, q, g, down in p.map(job, [0, 1, 4, 7]):
            print(f"rl seed {seed}: action {A}  reward/step while stopped {r_end:.3f}")
            print("   critic Q for z =", {round(k, 2): round(v, 2) for k, v in q.items()}, f"  true return staying {g:.2f}",
                  "  true return pushing down k steps:", {k: (round(v[0], 2), bool(v[1])) for k, v in down.items()})
