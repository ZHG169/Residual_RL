from .controllers import HandEngineeredController
from .envs import BlockInsertEnv, SawyerBlockInsertEnv
from .wrappers import ControlNoiseWrapper, ResidualWrapper

ROBOTS = {"floating": BlockInsertEnv, "sawyer": SawyerBlockInsertEnv}

HAND_DEFAULTS = {"hand_aim_error": 0.0, "hand_xy_tol": 0.003, "hand_gain": 0.5, "residual_scale": 1.0, "block_gap": 0.003,
                 "target_mode": "accumulate"}


def hand_kwargs(cfg: dict) -> dict:
    """The pi_H / residual / gap settings of a run's config.json; older runs do not have them."""
    return {k: cfg.get(k, v) for k, v in HAND_DEFAULTS.items()}


def make_env(residual: bool, noise_mu: float = 0.0, noise_sigma: float = 0.0, hand_max_speed: float = 1.0,
             hand_aim_error: float = 0.0, hand_xy_tol: float = 0.003, hand_gain: float = 0.5, residual_scale: float = 1.0,
             robot: str = "floating", render_mode=None, **env_kwargs):
    """residual=True -> Residual RL (u + pi_H); False -> Only RL / raw env.
    robot: "floating" = hand welded to a mocap body, "sawyer" = hand on a 7-DoF arm with joint motors."""
    env = ROBOTS[robot](render_mode=render_mode, **env_kwargs)
    env = ControlNoiseWrapper(env, mu=noise_mu, sigma=noise_sigma)
    if residual:
        env = ResidualWrapper(env, HandEngineeredController(action_scale=env.unwrapped.action_scale,
                                                            max_speed=hand_max_speed, aim_error=hand_aim_error,
                                                            xy_tol=hand_xy_tol, gain=hand_gain), scale=residual_scale)
    return env
