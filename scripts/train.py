"""Train TD3 with or without the hand-engineered controller (Residual RL vs Only RL).

    uv run python scripts/train.py --method residual --seed 0 --steps 500000
    uv run python scripts/train.py --method rl --seed 0 --block-rotation 0.1

Hyper-parameters follow rlkit's TD3 defaults (the implementation used in the paper).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F

from residual_rl.make_env import hand_kwargs, make_env
from residual_rl.policies import CriticLayerNormTD3Policy


class ResidualTD3(TD3):
    """TD3 that explores with policy + noise from step 0 (as in Algorithm 1 / rlkit),
    instead of SB3's uniform-random warm-up, which would drown out pi_H."""

    action_l2 = 0.0
    actor_lr = None  # None = same as the critic
    target_clip = None  # (low, high) limits of the critic target, None = off
    n_targets = n_above = n_below = 0  # targets seen / outside the limits since the last evaluation

    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        if self.actor_lr is not None:
            for g in self.actor.optimizer.param_groups:
                g["lr"] = self.actor_lr

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0, action_noise, n_envs)

    def train(self, gradient_steps, batch_size=100):
        """SB3's TD3 update; the only changes are the action penalty in the actor loss (RPL's action_l2)
        and the limits on the critic target (HER / RPL's clip_return)."""
        if self.action_l2 == 0.0 and self.target_clip is None:
            return super().train(gradient_steps, batch_size)
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])
        for _ in range(gradient_steps):
            self._n_updates += 1
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with torch.no_grad():
                noise = data.actions.clone().normal_(0, self.target_policy_noise)
                noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
                next_actions = (self.actor_target(data.next_observations) + noise).clamp(-1, 1)
                next_q = torch.cat(self.critic_target(data.next_observations, next_actions), dim=1)
                target_q = data.rewards + (1 - data.dones) * self.gamma * next_q.min(dim=1, keepdim=True)[0]
                if self.target_clip is not None:
                    low, high = self.target_clip
                    self.n_targets += len(target_q)
                    self.n_above += int((target_q > high).sum())
                    self.n_below += int((target_q < low).sum())
                    target_q = target_q.clamp(low, high)

            critic_loss = sum(F.mse_loss(q, target_q) for q in self.critic(data.observations, data.actions))
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            if self._n_updates % self.policy_delay == 0:
                u = self.actor(data.observations)
                actor_loss = -self.critic.q1_forward(data.observations, u).mean() + self.action_l2 * u.pow(2).mean()
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)


def evaluate(model, env, episodes, seed):
    succ, rets = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, ret = False, 0.0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            ret += r
            done = term or trunc
        succ.append(info["is_success"])
        rets.append(ret)
    return float(np.mean(succ)), float(np.mean(rets))


class EvalCallback(BaseCallback):
    def __init__(self, eval_env, out_dir: Path, every: int, episodes: int):
        super().__init__()
        self.eval_env, self.every, self.episodes = eval_env, every, episodes
        self.path = out_dir / "progress.csv"
        self.t0 = time.time()
        self._eval_seed = 10_000

    def _on_training_start(self):
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "success_rate", "avg_return", "wall_time", "clip_above", "clip_below"])
        self._log()

    def _log(self):
        s, r = evaluate(self.model, self.eval_env, self.episodes, self._eval_seed)
        m = self.model
        above, below = m.n_above / max(m.n_targets, 1), m.n_below / max(m.n_targets, 1)
        m.n_targets = m.n_above = m.n_below = 0
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([self.num_timesteps, s, r, time.time() - self.t0, above, below])
        if self.verbose or True:
            print(f"[{self.num_timesteps:>7d}] success={s:.2f} return={r:.2f} ({time.time() - self.t0:.0f}s)", flush=True)

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            self._log()
        return True


class MixedActionNoise(NormalActionNoise):
    """Gaussian exploration noise whose std is drawn anew from `sigmas` for every episode (SB3 calls reset() when one ends)."""

    def __init__(self, n, sigmas):
        super().__init__(np.zeros(n), np.zeros(n))
        self.sigmas = sigmas
        self.reset()

    def reset(self):
        self._sigma = np.full_like(self._mu, np.random.choice(self.sigmas))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["residual", "rl"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--block-rotation", type=float, default=0.0)
    p.add_argument("--noise-mu", type=float, default=0.0)
    p.add_argument("--noise-sigma", type=float, default=0.0)
    p.add_argument("--no-zero-init", dest="zero_init", action="store_false",
                   help="keep SB3's random init of the actor's last layer (default: 0, so the residual starts at pi_H)")
    p.add_argument("--tilt-penalty", type=float, default=0.1, help="lambda in Eq. 6")
    p.add_argument("--target-mode", choices=["accumulate", "hand"], default="accumulate",
                   help="accumulate: commanded target = previous target + u (capped 1 cm ahead of the hand, scenes v2+); "
                        "hand: target = current hand position + u (impedance-like, no wind-up)")
    p.add_argument("--move-penalty", type=float, default=0.0,
                   help="mu in Eq. 7: penalty on the horizontal displacement of the standing blocks [1/m]; 0 = Eq. 6")
    p.add_argument("--expl-noise", type=float, default=0.1)
    p.add_argument("--expl-noise-mix", type=float, nargs="+", default=None,
                   help="draw the exploration noise std from this list at every episode (overrides --expl-noise)")
    p.add_argument("--target-noise", type=float, default=0.2,
                   help="TD3 target policy smoothing std (TD3/SB3/rlkit default 0.2 = 2 mm/step here)")
    p.add_argument("--target-noise-clip", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of actor and critic")
    p.add_argument("--actor-lr", type=float, default=None, help="separate actor learning rate (default: same as --lr)")
    p.add_argument("--action-l2", type=float, default=0.0,
                   help="actor-loss penalty weight on mean(u^2) (RPL uses 1.0; 0 = off)")
    p.add_argument("--target-clip", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                   help="limit the critic target to [LOW, HIGH] (HER: [r_min / (1 - gamma), 0]); default: off as in TD3")
    p.add_argument("--critic-layernorm", action="store_true", help="LayerNorm after every hidden linear layer of the critic (not in the paper)")
    p.add_argument("--policy-delay", type=int, default=2,
                   help="critic updates per update of the actor and the target networks (TD3 default 2)")
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="multiplies the training reward (evaluation returns stay unscaled); scale --action-l2 along to keep their ratio")
    p.add_argument("--hand-max-speed", type=float, default=1.0,
                   help="per-axis speed limit of pi_H in normalized units (1.0 = 1 cm/step); no effect with --method rl")
    p.add_argument("--hand-aim-error", type=float, default=0.0,
                   help="pi_H aims at a goal that is off by U[-e, e] in x and y [m], redrawn every episode; no effect with --method rl")
    p.add_argument("--hand-xy-tol", type=float, default=0.003, help="pi_H starts to descend below this xy error, fully lifted at twice it [m]")
    p.add_argument("--hand-gain", type=float, default=0.5, help="P gain of pi_H (fraction of the error per step); no effect with --method rl")
    p.add_argument("--residual-scale", type=float, default=1.0,
                   help="limit of the residual per axis in normalized units (1.0 = 1 cm/step); no effect with --method rl")
    p.add_argument("--robot", choices=["floating", "sawyer"], default="floating",
                   help="floating hand (mocap weld) or 7-DoF Sawyer arm with joint motors")
    p.add_argument("--scene", choices=["v1", "v2", "v3", "v4", "v5"], default="v1",
                   help="v2: friction 0.3, 3 mm chamfer, 3-DOF blocks, target at most 1 cm ahead of the hand")
    p.add_argument("--block-gap", type=float, default=0.003, help="free space on each side of the held block [m]")
    p.add_argument("--checkpoint-every", type=int, default=0, help="save model every N steps (0 = only at the end)")
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--out", default="runs/default")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    torch.set_num_threads(1)
    out = Path(a.out) / a.method / f"seed_{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    kw = dict(
        residual=a.method == "residual",
        block_rotation_range=a.block_rotation,
        noise_mu=a.noise_mu,
        noise_sigma=a.noise_sigma,
        tilt_penalty=a.tilt_penalty,
        move_penalty=a.move_penalty,
        hand_max_speed=a.hand_max_speed,
        robot=a.robot,
        scene=a.scene,
        **hand_kwargs(vars(a)),
    )
    env, eval_env = make_env(**kw), make_env(**kw)
    if a.reward_scale != 1.0:
        env = gym.wrappers.TransformReward(env, lambda r: a.reward_scale * r)
    env.reset(seed=a.seed)

    noise = NormalActionNoise(np.zeros(3), a.expl_noise * np.ones(3))
    if a.expl_noise_mix:
        np.random.seed(a.seed)  # SB3 seeds only when the model is built, after the first draw
        noise = MixedActionNoise(3, a.expl_noise_mix)
    model = ResidualTD3(
        CriticLayerNormTD3Policy if a.critic_layernorm else "MlpPolicy",
        env,
        learning_rate=a.lr,
        buffer_size=1_000_000,
        learning_starts=1000,
        batch_size=128,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        policy_delay=a.policy_delay,
        target_policy_noise=a.target_noise,
        target_noise_clip=a.target_noise_clip,
        action_noise=noise,
        policy_kwargs=dict(net_arch=[400, 300]),
        seed=a.seed,
        device=a.device,
        verbose=0,
    )
    model.action_l2 = a.action_l2
    model.actor_lr = a.actor_lr
    model.target_clip = a.target_clip
    if a.zero_init:
        last = [m for m in model.actor.mu if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        model.actor_target.load_state_dict(model.actor.state_dict())
    callbacks = [EvalCallback(eval_env, out, a.eval_every, a.eval_episodes)]
    if a.checkpoint_every > 0:
        model.save(out / "checkpoints" / "model_0_steps")  # the untrained policy
        callbacks.append(CheckpointCallback(a.checkpoint_every, str(out / "checkpoints"), name_prefix="model"))
    model.learn(a.steps, callback=CallbackList(callbacks))
    model.save(out / "model")


if __name__ == "__main__":
    main()
