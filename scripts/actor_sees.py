"""What do the succeeding and the failing Only RL actors see, and what do they answer?  Test 27 (noise 0.1) vs test 26 (mixed noise).

    PYTHONPATH=.:scripts uv run python scripts/actor_sees.py

A. One episode from the same start: input (held block - goal, blocks, force) -> action.
B. Same inputs for everyone: the states of the succeeding actors, answered by every actor; does its critic prefer down to stay?
C. What exploration noise does to a succeeding actor: the experience that would enter the replay buffer.
D. Same seed of test 26, 10K steps apart, success -> failure: where does it end, how different are the actions on the same inputs?
"""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
from z_blame import load, mm
from residual_rl.make_env import hand_kwargs, make_env

T = "runs/tune/sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_%s/rot_0.0/rl/seed_%d"
RUN = {"t26": "500k_rl", "t27": "n0.1_rl"}


def setup(test, s, step):
    run = Path(T % (RUN[test], s)); c = json.loads((run / "config.json").read_text())
    env = make_env(residual=False, block_rotation_range=c["block_rotation"], tilt_penalty=c["tilt_penalty"], hand_max_speed=c["hand_max_speed"],
                   robot=c["robot"], scene=c["scene"], **hand_kwargs(c))
    return env, load(run, step)


def episode(env, m, seed, sigma=0.0, rng=None):
    o, _ = env.reset(seed=seed); S, U, R, I = [], [], [], []
    for _ in range(100):
        u = m.predict(o, deterministic=True)[0]
        if sigma: u = np.clip(u + rng.normal(0, sigma, 3), -1, 1).astype(np.float32)
        S.append(o); U.append(u); o, r, *_, i = env.step(u); R.append(r); I.append(i)
    return np.array(S), np.array(U), np.array(R), I, o


def tilt(I): return np.array([max(abs(i["tilt_left"]), abs(i["tilt_right"])) for i in I])
def move(I): return np.array([max(i["move_left"], i["move_right"]) * 1000 for i in I])


def job_a(a):
    test, s, step = a; env, m = setup(test, s, step); S, U, R, I, o = episode(env, m, 170000)
    return a, S, U, R, tilt(I), move(I), I[-1]["is_success"]


def job_b(a):
    test, s, step, S = a; _, m = setup(test, s, step)
    U = m.predict(S, deterministic=True)[0]; q = []
    for d in (-0.3, 0.0):
        V = U.copy(); V[:, 2] = d
        with torch.no_grad(): q.append(m.critic.q1_forward(torch.as_tensor(S), torch.as_tensor(V)).numpy().ravel())
    return pd.DataFrame(dict(test=test, seed=s, step=step, z=mm(S)[:, 2], uz=U[:, 2], down_better=q[0] > q[1]))


def job_c(a):
    s, sigma = a; env, m = setup("t27", s, 200000); rng = np.random.default_rng(s); out = []
    for ep in range(30):
        S, U, R, I, o = episode(env, m, 171000 + ep, sigma, rng); z = mm(S)[:, 2]
        out.append(dict(sigma=sigma, ok=I[-1]["is_success"], ret=R.sum(), tilted=tilt(I).max() > .1, moved=move(I).max() > 20, in_gap=(z < 30).mean(), at_goal=np.mean([i["dist"] < .01 for i in I]), max_tilt=tilt(I).max()))
    return out


def job_d(a):
    s, st = a; out = {}; keep = None
    for k in (st, st + 10000):
        env, m = setup("t26", s, k); E = [episode(env, m, 172000 + e) for e in range(10)]
        p = np.median([mm(e[4]) for e in E], 0); out[k] = (np.mean([e[3][-1]["is_success"] for e in E]), p, max(tilt(e[3])[-1] for e in E))
        if keep is None: keep = (np.concatenate([e[0] for e in E]), np.concatenate([e[1] for e in E]))
        else: diff = np.abs(m.predict(keep[0], deterministic=True)[0] - keep[1]).mean(0)
    (r0, p0, t0), (r1, p1, t1) = out[st], out[st + 10000]
    return dict(seed=s, step=st, before=r0, after=r1, x0=p0[0], y0=p0[1], z0=p0[2], x1=p1[0], y1=p1[1], z1=p1[2], tilt1=t1, dux=diff[0], duy=diff[1], duz=diff[2])


if __name__ == "__main__":
    pd.set_option("display.width", 220); torch.set_num_threads(1)
    with Pool(20) as P:
        A = P.map(job_a, [("t27", s, 200000) for s in range(10)] + [("t26", s, 200000) for s in range(10)])
        for (test, s, step), S, U, R, ti, mo, ok in A:
            if (test, s) not in (("t27", 0), ("t26", 0), ("t26", 1)): continue
            p = mm(S); print(f"\nA. {test} seed {s} {step} ok={ok}")
            print(pd.DataFrame(np.c_[np.arange(100), p, S[:, 3:6], U, R, ti, mo], columns="t x y z fx fy fz ux uy uz r tilt move".split()).iloc[[0, 5, 10, 15, 20, 25, 30, 40, 60, 99]].round(3).to_string(index=False))
        print("\nend of episode, all seeds"); print(pd.DataFrame([dict(test=a[0], seed=a[1], ok=ok, **dict(zip("xyz", mm(S)[-1])), uz=U[-1, 2], tilt=ti[-1], move=mo[-1]) for a, S, U, R, ti, mo, ok in A]).round(3).to_string(index=False))
        B = np.concatenate([a[1] for a in A[:10] if a[6]])
        d = pd.concat(P.map(job_b, [("t27", s, 200000, B) for s in range(10)] + [("t26", s, 200000, B) for s in range(10)]))
        d["height"] = pd.cut(d.z, [-50, 5, 30, 60, 90, 200], labels=["at goal", "5-30", "30-60", "60-90", ">90"])
        print("\nB. same inputs"); print(d.groupby(["test", "height"], observed=True).agg(n=("uz", "size"), uz=("uz", "mean"), uz_med=("uz", "median"), going_down=("uz", lambda x: (x < -.03).mean()), critic_down=("down_better", "mean")).round(3).to_string())
        print(d[d.z.between(5, 90)].groupby(["test", "seed"]).agg(uz=("uz", "mean"), critic_down=("down_better", "mean")).unstack(0).round(3).to_string())
        c = pd.DataFrame(sum(P.map(job_c, [(s, g) for g in (0.0, .1, .3, .5) for s in range(10)]), []))
        print("\nC. succeeding actor + noise"); print(c.astype(float).groupby("sigma").mean().round(3).to_string())
        b = pd.read_csv("runs/diagnostics/checkpoints_sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_500k_rl.csv"); b = b[b.method == "rl"]
        q = b.pivot(index="step", columns="seed", values="success"); J = [(s, k) for s in q for k in q.index[:-1] if q.loc[k, s] > .9 and q.loc[k + 10000, s] < .1]
        e = pd.DataFrame(P.map(job_d, J)); print("\nD. success -> failure 10K later, test 26"); print(e.round(3).to_string(index=False)); print(e.drop(columns=["seed", "step"]).median().round(3).to_dict())
