"""Where do the policies end up and what does the critic believe?  Per run and checkpoint, deterministic episodes.

    PYTHONPATH=.:scripts uv run python scripts/clip_probe.py --runs runs/tune/<a>/rot_0.0/residual runs/tune/<b>/rot_0.0/residual --steps 50000 300000
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3

from residual_rl.envs.block_insert import POS_SCALE
from residual_rl.make_env import hand_kwargs, make_env


def job(args):
    run, step, episodes = args
    torch.set_num_threads(1)
    cfg = json.loads((run / "config.json").read_text())
    env = make_env(residual=True, block_rotation_range=cfg["block_rotation"], tilt_penalty=cfg["tilt_penalty"],
                   hand_max_speed=cfg["hand_max_speed"], robot=cfg["robot"], scene=cfg["scene"], **hand_kwargs(cfg))
    m = TD3.load(run / "checkpoints" / f"model_{step}_steps.zip", device="cpu")
    out = []
    for ep in range(episodes):
        o, _ = env.reset(seed=110_000 + ep)
        obs, act, rew, tilt = [], [], [], []
        for _ in range(100):
            a = m.predict(o, deterministic=True)[0]
            obs.append(o); act.append(a)
            o, r, *_, info = env.step(a)
            rew.append(r)
            tilt.append(max(abs(info["tilt_left"]), abs(info["tilt_right"])))
        with torch.no_grad():
            q = torch.cat(m.critic(torch.as_tensor(np.array(obs)), torch.as_tensor(np.array(act))), 1).min(1)[0].numpy()
        # true Q of the first state: 100 real rewards, then the last one forever
        g = float(np.dot(rew, 0.99 ** np.arange(100)) + 0.99**100 * rew[-1] / 0.01)
        end = np.abs(o[9:12]) * POS_SCALE * 100
        far = np.array([np.abs(x[9:11]).max() for x in obs]) * POS_SCALE * 100
        out.append([info["is_success"], np.sum(rew), q[0], g, (q > 0).mean(), *end, max(tilt) > 0.1, (far > 9).mean(), np.abs(act).mean(), (np.abs(act) > 0.95).mean()])
    cols = ["success", "ret", "Q0", "true_Q0", "Q_pos", "end_x", "end_y", "end_z", "tilted", "edge", "abs_u", "saturated"]
    return dict(run=run.parents[2].name[-12:], seed=run.name, step=step, **dict(zip(cols, np.mean(out, 0))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[50_000, 100_000, 200_000, 300_000])
    p.add_argument("--episodes", type=int, default=40)
    a = p.parse_args()
    jobs = [(d, s, a.episodes) for r in a.runs for d in sorted(Path(r).glob("seed_*")) for s in a.steps]
    with Pool(28) as pool:
        df = pd.DataFrame(pool.map(job, jobs, chunksize=1))
    pd.set_option("display.width", 220)
    print(df.drop(columns="seed").groupby(["run", "step"]).mean().round(2).to_string())
    print(df[df.step == max(a.steps)].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
