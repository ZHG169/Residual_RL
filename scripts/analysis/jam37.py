"""Test 37: why a jammed episode never backs off.

A) pi_H alone on its 9 failing starts: what it sees and commands while jammed, and what happens if it is
   forced to lift / shift for a few steps and then handed back.
B) Residual seed 6 (200K) on its 5 failing starts: the critic's score for lifting vs what lifting really earns.
Run from repro/ with PYTHONPATH=.:scripts.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import FORCE_SCALE, POS_SCALE
from residual_rl.make_env import hand_kwargs, make_env

R = Path("runs/tune/sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1/rot_0.0/residual/seed_6")
HAND_FAIL = [50001, 50004, 50007, 50027, 50057, 50058, 50084, 50092, 50095]
RES_FAIL = [50001, 50004, 50058, 50084, 50092]
T0, G = 40, 0.99


def env_model():
    torch.set_num_threads(1)
    c = json.loads((R / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=0.0, tilt_penalty=c["tilt_penalty"], robot=c["robot"], scene=c["scene"],
                   hand_max_speed=c["hand_max_speed"], **hand_kwargs(c))
    return env, TD3.load(R / "model.zip", device="cpu")


def episode(env, base, start, override=None):
    """base(o) -> residual action; override(k, o, u) replaces it from step T0 on (k = steps since T0)."""
    o, _ = env.reset(seed=start)
    O, U, Hs, Rw = [], [], [], []
    for t in range(100):
        u = base(o)
        if override is not None and t >= T0:
            u = override(t - T0, o, u)
        O.append(o), U.append(u), Hs.append(env.controller(o))
        o, r, *_, info = env.step(np.asarray(u, np.float32))
        Rw.append(r)
    return np.array(O), np.array(U), np.array(Hs), np.array(Rw), float(info["is_success"])


def disc(Rw):
    return float((G ** np.arange(100 - T0) * Rw[T0:]).sum())


def hand_job(start):
    env, _ = env_model()
    zero = lambda o: np.zeros(3, np.float32)  # noqa: E731
    O, U, Hs, Rw, ok = episode(env, zero, start)
    t = T0
    held = O[t][9:12] * POS_SCALE * 1000
    info = dict(start=start, ok=ok, held_mm=held.round(2).tolist(), xy_err_mm=float(np.hypot(*held[:2])),
                piH=Hs[t].round(3).tolist(), force_N=(O[t][3:6] * FORCE_SCALE).round(1).tolist(),
                x_mm_t20_t99=[round(float(O[k][9] * POS_SCALE * 1000), 2) for k in (20, 40, 60, 80, 99)])

    def lift(n):  # cancel pi_H and go up n steps (net +0.5 per step), then hand back
        return lambda k, o, u: np.array([0, 0, 1.0]) if k < n else u

    def lift_center(n):  # also push xy to the centre while lifting
        def f(k, o, u):
            if k >= n:
                return u
            x = o[9:12] * POS_SCALE * 100  # cm
            return np.array([np.clip(-x[0], -.5, .5), np.clip(-x[1], -.5, .5), 1.0]) - env.controller(o) * [1, 1, 0]
        return f

    def slide(k, o, u):  # only xy towards the centre, pi_H keeps pressing
        x = o[9:12] * POS_SCALE * 100
        return np.array([np.clip(-x[0], -.5, .5), np.clip(-x[1], -.5, .5), 0.0]) if k < 10 else u

    tests = {"stay": None, "lift 1": lift(1), "lift 3": lift(3), "lift 5": lift(5), "lift 3 + centre": lift_center(3), "slide only": slide}
    info["tests"] = {n: episode(env, zero, start, f)[4] for n, f in tests.items()}
    return info


def res_job(start):
    env, m = env_model()
    pol = lambda o: m.predict(o, deterministic=True)[0]  # noqa: E731
    O, U, Hs, Rw, ok = episode(env, pol, start)
    s = torch.as_tensor(O[T0])[None]
    q = lambda a: m.critic.q1_forward(s, torch.as_tensor(np.asarray(a, np.float32))[None]).item()  # noqa: E731
    out = dict(start=start, ok=ok, held_mm=(O[T0][9:12] * POS_SCALE * 1000).round(2).tolist(), u=U[T0].round(3).tolist(),
               piH=Hs[T0].round(3).tolist())
    with torch.no_grad():
        out["Q_policy"] = q(U[T0])
        out["Q_up"] = {z: q([U[T0][0], U[T0][1], z]) for z in (0.0, 0.5, 1.0)}
    out["G_stay"] = disc(Rw)
    out["true"] = {}
    for n in (1, 3, 5):
        f = lambda k, o, u, n=n: np.array([u[0], u[1], 1.0]) if k < n else u  # noqa: E731
        _, _, _, Rw2, ok2 = episode(env, pol, start, f)
        out["true"][n] = (disc(Rw2), ok2)
    return out


if __name__ == "__main__":
    with Pool(14) as p:
        H = p.map(hand_job, HAND_FAIL, chunksize=1)
        Rr = p.map(res_job, RES_FAIL, chunksize=1)
    print("=== A) pi_H alone, state at step", T0)
    for h in H:
        print(h["start"], "ok", h["ok"], "held", h["held_mm"], "xy_err %.2f mm" % h["xy_err_mm"], "piH", h["piH"], "F", h["force_N"], "x(t)", h["x_mm_t20_t99"])
    for n in H[0]["tests"]:
        print("  %-16s success %d/%d" % (n, sum(h["tests"][n] for h in H), len(H)))
    print("=== B) Residual seed 6, state at step", T0)
    for r in Rr:
        print(r["start"], "ok", r["ok"], "held", r["held_mm"], "u", r["u"], "piH", r["piH"], "Q(policy) %.2f" % r["Q_policy"],
              "Q(z=0/.5/1)", [round(v, 2) for v in r["Q_up"].values()], "G_stay %.2f" % r["G_stay"],
              "lift n -> (G, ok)", {n: (round(g, 2), ok) for n, (g, ok) in r["true"].items()})
