from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import TrainConfig
from .rollout import RolloutBuffer


@dataclass
class PPOStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float


def compute_gae(
    buffer: RolloutBuffer,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(buffer.rewards)
    last_gae_lam = 0.0

    for t in reversed(range(buffer.rewards.shape[0])):
        if t == buffer.rewards.shape[0] - 1:
            next_nonterminal = 1.0 - next_done
            next_values = next_value
        else:
            next_nonterminal = 1.0 - buffer.dones[t]
            next_values = buffer.values[t + 1]
        delta = buffer.rewards[t] + gamma * next_values * next_nonterminal - buffer.values[t]
        last_gae_lam = delta + gamma * gae_lambda * next_nonterminal * last_gae_lam
        advantages[t] = last_gae_lam

    returns = advantages + buffer.values
    return advantages, returns


def ppo_update(
    agent: nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    config: TrainConfig,
) -> PPOStats:
    batch_size = config.num_envs * config.num_steps
    obs = buffer.obs.reshape(batch_size, -1)
    actions = buffer.actions.reshape(batch_size)
    old_logprobs = buffer.logprobs.reshape(batch_size)
    old_values = buffer.values.reshape(batch_size)
    advantages = advantages.reshape(batch_size)
    returns = returns.reshape(batch_size)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch_indices = np.arange(batch_size)

    last_policy_loss = 0.0
    last_value_loss = 0.0
    last_entropy = 0.0
    last_approx_kl = 0.0
    last_clip_fraction = 0.0

    for _ in range(config.update_epochs):
        np.random.shuffle(batch_indices)
        for start in range(0, batch_size, config.minibatch_size):
            mb_indices = batch_indices[start : start + config.minibatch_size]

            _, new_logprob, entropy, new_value = agent.get_action_and_value(
                obs[mb_indices],
                actions[mb_indices],
            )
            log_ratio = new_logprob - old_logprobs[mb_indices]
            ratio = log_ratio.exp()

            with torch.no_grad():
                old_approx_kl = (-log_ratio).mean()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = ((ratio - 1.0).abs() > config.clip_coef).float().mean()

            mb_advantages = advantages[mb_indices]
            policy_loss_1 = -mb_advantages * ratio
            policy_loss_2 = -mb_advantages * torch.clamp(
                ratio,
                1.0 - config.clip_coef,
                1.0 + config.clip_coef,
            )
            policy_loss = torch.max(policy_loss_1, policy_loss_2).mean()

            new_value = new_value.view(-1)
            value_loss_unclipped = (new_value - returns[mb_indices]) ** 2
            value_clipped = old_values[mb_indices] + torch.clamp(
                new_value - old_values[mb_indices],
                -config.clip_coef,
                config.clip_coef,
            )
            value_loss_clipped = (value_clipped - returns[mb_indices]) ** 2
            value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

            entropy_loss = entropy.mean()
            loss = policy_loss - config.entropy_coef * entropy_loss + config.value_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()

            last_policy_loss = float(policy_loss.item())
            last_value_loss = float(value_loss.item())
            last_entropy = float(entropy_loss.item())
            last_approx_kl = float(approx_kl.item())
            last_clip_fraction = float(clip_fraction.item())

        if config.target_kl is not None and old_approx_kl > config.target_kl:
            break

    return PPOStats(
        policy_loss=last_policy_loss,
        value_loss=last_value_loss,
        entropy=last_entropy,
        approx_kl=last_approx_kl,
        clip_fraction=last_clip_fraction,
    )
