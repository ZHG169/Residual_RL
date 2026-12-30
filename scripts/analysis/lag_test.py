"""Commanded (mocap) vs actual held-block x when the block reaches the top height, pi_H failing starts."""
from multiprocessing import Pool
import numpy as np
from residual_rl.make_env import make_env
FAIL = [50001, 50004, 50007, 50027, 50057, 50058, 50084, 50092, 50095]
def run(job):
    name, hz, gain, speed = job
    fs = int(round(500 / hz)); steps = int(round(100 * hz / 25))
    env = make_env(residual=True, robot="sawyer", scene="v5", block_gap=0.002, tilt_penalty=0.1, hand_gain=gain,
                   hand_max_speed=speed, frame_skip=fs, max_episode_steps=steps)
    e = env.unwrapped; rows = []
    for s in FAIL:
        env.reset(seed=s)
        for t in range(steps):
            q = (e.ee_pos() - e._goal) * 1000
            cmd = (e.data.mocap_pos[e._mocap_id] + e._held_offset - e._goal) * 1000
            if q[2] <= 96: rows.append((q[0], cmd[0], q[2], cmd[2])); break
            env.step(np.zeros(3, np.float32))
    r = np.array(rows)
    return name, r[:, 0].mean(), r[:, 1].mean(), r[:, 3].mean()
if __name__ == "__main__":
    J = [("25 Hz baseline", 25, 0.3, 0.5), ("50 Hz same physics", 50, 1 - 0.7 ** 0.5, 0.25), ("50 Hz, 25 Hz per-step params", 50, 0.3, 0.5)]
    with Pool(3) as p:
        for name, ax, cx, cz in p.map(run, J):
            print(f"{name:30s} at top height: actual x {ax:+.2f} mm, commanded x {cx:+.2f} mm (lag {ax-cx:+.2f}), commanded z {cz:.1f} mm (actual 96)")
