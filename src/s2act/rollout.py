from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RolloutBuffer:
    obs: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor

    @classmethod
    def create(
        cls,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        device: torch.device,
    ) -> "RolloutBuffer":
        return cls(
            obs=torch.zeros((num_steps, num_envs, obs_dim), device=device),
            actions=torch.zeros((num_steps, num_envs), device=device, dtype=torch.long),
            logprobs=torch.zeros((num_steps, num_envs), device=device),
            rewards=torch.zeros((num_steps, num_envs), device=device),
            dones=torch.zeros((num_steps, num_envs), device=device),
            values=torch.zeros((num_steps, num_envs), device=device),
        )
