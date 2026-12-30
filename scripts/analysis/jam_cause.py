"""Test 37 pi_H: state when the held block's bottom reaches the standing blocks' top (held centre z = 95 mm above goal),
failures vs successes, and pi_H variants (no training)."""
from multiprocessing import Pool
import numpy as np
from residual_rl.make_env import make_env
from residual_rl.envs.block_insert import POS_SCALE

def run(job):
    name, kw = job
    env = make_env(residual=True, robot="sawyer", scene="v5", block_gap=0.002, tilt_penalty=0.1, hand_gain=kw.get("gain", 0.3),
                   hand_max_speed=0.5, hand_xy_tol=kw.get("tol", 0.003))
    env.controller.hover = kw.get("hover", 0.03)
    e = env.unwrapped; rows = []
    for s in range(50000, 50100):
        o, _ = env.reset(seed=s); x0 = o[9] * POS_SCALE * 1000; cross = None; prev = None
        for t in range(100):
            held = e.ee_pos() - e._goal
            if cross is None and held[2] * 1000 <= 96:
                cross = (t, held[0] * 1000, held[1] * 1000, np.degrees(e.hand_rotation()), (e.ee_pos()[0] - prev[0]) * 1000 if prev is not None else 0)
            prev = e.ee_pos()
            o, r, _, _, i = env.step(np.zeros(3, np.float32))
        rows.append((s, x0, i["is_success"], cross))
    return name, rows

if __name__ == "__main__":
    V = [("now (P 0.3, tol 3 mm, hover 3 cm)", {}), ("hover 10 cm, tol 3 mm", {"hover": 0.10}),
         ("hover 10 cm, tol 2 mm", {"hover": 0.10, "tol": 0.002}), ("hover 10 cm, tol 1 mm", {"hover": 0.10, "tol": 0.001}),
         ("P 0.5", {"gain": 0.5})]
    with Pool(5) as p: res = p.map(run, V)
    for name, rows in res:
        ok = np.array([r[2] for r in rows]); st = [r[3][0] for r in rows if r[3]]
        print(f"{name:36s} success {ok.mean():.2f}  mean step reaching top height {np.mean(st) if st else float('nan'):.1f}")
    rows = res[0][1]
    print("\nbaseline at the crossing (held centre 96 mm above goal):")
    for lab, sel in (("fail", [r for r in rows if not r[2]]), ("success", [r for r in rows if r[2]])):
        c = np.array([r[3] for r in sel]); x0 = np.array([r[1] for r in sel])
        print(f" {lab:8s} n={len(sel):3d} start x {x0.min():+.1f}..{x0.max():+.1f} | step {c[:,0].mean():.1f} | x err {c[:,1].mean():+.2f} ({c[:,1].min():+.2f}..{c[:,1].max():+.2f}) mm | |y| {np.abs(c[:,2]).mean():.2f} | hand tilt {c[:,3].mean():.2f} deg ({c[:,3].min():.2f}..{c[:,3].max():.2f}) | x speed {c[:,4].mean():+.2f} mm/step")
    s = [r for r in rows if r[2] and r[1] > 12]
    c = np.array([r[3] for r in s]); print(f" success with start x > 12 mm: n={len(s)}, x err {c[:,1].mean():+.2f}, tilt {c[:,3].mean():.2f}")
