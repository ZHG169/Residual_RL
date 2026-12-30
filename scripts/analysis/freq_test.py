"""pi_H success vs control frequency.  'same physics' keeps speed [cm/s], the error time constant and the episode
length [s] fixed: per-step speed = 0.5 * 25/f cm, per-step gain = 1 - 0.7**(25/f), steps = 100 * f/25."""
from multiprocessing import Pool
import numpy as np
from residual_rl.make_env import make_env

def run(job):
    name, hz, gain, speed = job
    fs = int(round(500 / hz)); steps = int(round(100 * hz / 25))
    env = make_env(residual=True, robot="sawyer", scene="v5", block_gap=0.002, tilt_penalty=0.1, hand_gain=gain,
                   hand_max_speed=speed, frame_skip=fs, max_episode_steps=steps)
    e = env.unwrapped; ok = []; arr = []; tarr = []
    for s in range(50000, 50100):
        env.reset(seed=s); cross = None
        for t in range(steps):
            q = (e.ee_pos() - e._goal) * 1000
            if cross is None and q[2] <= 96: cross = (q[0], t * e.dt)
            *_, i = env.step(np.zeros(3, np.float32))
        ok.append(i["is_success"]); x0 = None
        if cross: arr.append(cross[0]); tarr.append(cross[1])
    right = [a for a in arr if True]
    return name, hz, gain, speed, np.mean(ok), np.max(arr), np.mean(tarr)

if __name__ == "__main__":
    J = []
    for hz in (12.5, 25, 50, 100):
        J.append((f"same physics {hz:g} Hz", hz, 1 - 0.7 ** (25 / hz), 0.5 * 25 / hz))
    J += [("25 Hz, descend 0.25 cm/step", 25, 0.3, 0.25),
          ("50 Hz, 25 Hz per-step params", 50, 0.3, 0.5),
          ("12.5 Hz, 25 Hz per-step params", 12.5, 0.3, 0.5)]
    with Pool(len(J)) as p:
        for name, hz, g, v, ok, amax, tc in p.map(run, J):
            print(f"{name:32s} gain/step {g:.3f}  speed {v:.3f} cm/step = {v*hz:.1f} cm/s | success {ok:.2f} | worst x at top {amax:+.2f} mm | reaches top at {tc:.2f} s")
