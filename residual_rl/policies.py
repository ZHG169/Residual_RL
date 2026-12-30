"""TD3 policy with LayerNorm in the critic only (test 22).  In its own module so that TD3.load can find it."""

import torch
from stable_baselines3.td3.policies import TD3Policy


class CriticLayerNormTD3Policy(TD3Policy):
    """Linear -> LayerNorm -> ReLU in every hidden layer of both Q networks; the actor is unchanged."""

    def make_critic(self, features_extractor=None):
        critic = super().make_critic(features_extractor)
        for i, q_net in enumerate(critic.q_networks):
            layers = []
            for m in q_net[:-1]:
                layers.append(m)
                if isinstance(m, torch.nn.Linear):
                    layers.append(torch.nn.LayerNorm(m.out_features))
            critic.q_networks[i] = torch.nn.Sequential(*layers, q_net[-1])
            setattr(critic, f"qf{i}", critic.q_networks[i])
        return critic.to(self.device)
