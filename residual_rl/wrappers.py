import gymnasium as gym
import numpy as np


class ControlNoiseWrapper(gym.ActionWrapper):
    """u'_t = u_t + N(mu, sigma^2)  (Eq. 8), applied to the final command."""

    def __init__(self, env, mu: float = 0.0, sigma: float = 0.0):
        super().__init__(env)
        self.mu, self.sigma = mu, sigma

    def action(self, action):
        if self.mu == 0.0 and self.sigma == 0.0:
            return action
        noise = self.np_random.normal(self.mu, self.sigma, size=np.shape(action)) if self.sigma > 0 else self.mu
        return action + noise


class ResidualWrapper(gym.Wrapper):
    """Executes scale * u_t + pi_H(s_t) (Algorithm 1, line 6; scale = 1 in the paper).

    The agent only sees and stores its own action u_t, so any off-policy RL
    algorithm learns the residual on top of the fixed controller.
    """

    def __init__(self, env, controller, scale: float = 1.0):
        super().__init__(env)
        self.controller = controller
        self.scale = scale
        self._obs = None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        self.controller.reset(self.env.unwrapped.np_random)
        return self._obs, info

    def step(self, action):
        u = self.scale * np.asarray(action) + self.controller(self._obs)
        self._obs, reward, terminated, truncated, info = self.env.step(u)
        return self._obs, reward, terminated, truncated, info


class ControllerPolicy:
    """Wraps pi_H so it can be evaluated like an SB3 policy (hand-engineered baseline)."""

    def __init__(self, controller):
        self.controller = controller

    def predict(self, obs, deterministic=True):
        return self.controller(obs), None
