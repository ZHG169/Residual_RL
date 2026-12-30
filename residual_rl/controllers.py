"""Hand-engineered controller pi_H(s_m) for the block insertion task.

A Cartesian P-controller that only uses robot-side state (held block position
relative to the goal): align above the gap, then descend.  The descent height is
a continuous function of the xy error.  It solves the nominal task but has no
notion of the standing blocks, so it fails when they are rotated or when the
command is biased/noisy.
"""

import numpy as np

from .envs.block_insert import POS_SCALE

# observation layout, see BlockInsertEnv._get_obs
HELD = slice(9, 12)


class HandEngineeredController:
    def __init__(self, action_scale: float = 0.01, gain: float = 0.5, hover: float = 0.03, xy_tol: float = 0.003,
                 max_speed: float = 1.0, aim_error: float = 0.0):
        self.action_scale = action_scale
        self.gain = gain
        self.hover = hover
        self.xy_tol = xy_tol
        self.max_speed = max_speed  # per-axis limit in normalized units (1.0 = 1 cm/step)
        self.aim_error = aim_error  # the goal it aims at is off by U[-aim_error, aim_error] in x and y [m], redrawn every episode
        self._offset = np.zeros(3)

    def reset(self, rng):
        if self.aim_error > 0:
            self._offset[:2] = rng.uniform(-self.aim_error, self.aim_error, size=2)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        err = self._offset - np.asarray(obs)[..., HELD] * POS_SCALE  # (believed) goal - held block position [m]
        xy_err = np.linalg.norm(err[..., :2], axis=-1)
        # target height: `hover` above the goal when misaligned, goal height when aligned
        err = err.copy()
        err[..., 2] += self.hover * np.clip(xy_err / self.xy_tol - 1.0, 0.0, 1.0)
        return np.clip(self.gain * err / self.action_scale, -self.max_speed, self.max_speed).astype(np.float32)
