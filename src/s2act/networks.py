from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.distributions import Categorical

from .activations import SoftReLLIF


def layer_init(layer: nn.Linear, std: float = 1.0, bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
    ) -> None:
        super().__init__()
        if len(hidden_sizes) != 2:
            raise ValueError("This starter S2Act network expects exactly two hidden layers.")

        h1, h2 = hidden_sizes
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)

        self.fc1 = layer_init(nn.Linear(obs_dim, h1))
        self.fc2 = layer_init(nn.Linear(h1, h2))
        self.activation = SoftReLLIF()
        self.actor_head = layer_init(nn.Linear(h2, action_dim), std=0.01)
        self.critic_head = layer_init(nn.Linear(h2, 1), std=1.0)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.fc1(obs))
        x = self.activation(self.fc2(x))
        return x

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_head(self.features(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.features(obs))

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.logits(obs)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.value(obs).squeeze(-1)

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.logits(obs), dim=-1)
