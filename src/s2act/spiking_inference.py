from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np
import torch

from .evaluate import load_agent
from .networks import ActorCritic


def sampled_spike_rate(
    rate_activation: torch.Tensor,
    spike_steps: int,
    rate_scale: float,
    generator: torch.Generator,
) -> torch.Tensor:
    probability = torch.clamp(rate_activation / rate_scale, 0.0, 1.0)
    expanded = probability.unsqueeze(0).expand(spike_steps, *probability.shape)
    spikes = torch.bernoulli(expanded, generator=generator)
    return spikes.mean(dim=0) * rate_scale


@torch.no_grad()
def spiking_logits(
    agent: ActorCritic,
    obs: torch.Tensor,
    spike_steps: int,
    rate_scale: float,
    generator: torch.Generator,
) -> torch.Tensor:
    h1_rate = agent.activation(agent.fc1(obs))
    h1_spikes = sampled_spike_rate(h1_rate, spike_steps, rate_scale, generator)
    h2_rate = agent.activation(agent.fc2(h1_spikes))
    h2_spikes = sampled_spike_rate(h2_rate, spike_steps, rate_scale, generator)
    return agent.actor_head(h2_spikes)


@torch.no_grad()
def compare_rate_and_spiking(
    checkpoint: str,
    env_id: str,
    episodes: int,
    seed: int,
    device: torch.device,
    spike_steps: int,
    rate_scale: float,
) -> dict[str, float]:
    agent, _ = load_agent(checkpoint, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    env = gym.make(env_id)

    returns: list[float] = []
    agreements = 0
    decisions = 0

    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        episode_return = 0.0

        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            rate_action = int(agent.deterministic_action(obs_tensor).item())
            spike_action = int(
                torch.argmax(
                    spiking_logits(agent, obs_tensor, spike_steps, rate_scale, generator),
                    dim=-1,
                ).item()
            )
            agreements += int(rate_action == spike_action)
            decisions += 1

            obs, reward, terminated, truncated, _ = env.step(spike_action)
            done = terminated or truncated
            episode_return += float(reward)

        returns.append(episode_return)

    env.close()
    return {
        "mean_spiking_return": float(np.mean(returns)),
        "std_spiking_return": float(np.std(returns)),
        "action_agreement": agreements / max(decisions, 1),
        "decisions": float(decisions),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Approximate local spiking inference for S2Act.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/s2act_cartpole.pt")
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--spike-steps", type=int, default=50)
    parser.add_argument("--rate-scale", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = compare_rate_and_spiking(
        checkpoint=args.checkpoint,
        env_id=args.env_id,
        episodes=args.episodes,
        seed=args.seed,
        device=torch.device(args.device),
        spike_steps=args.spike_steps,
        rate_scale=args.rate_scale,
    )
    print(f"checkpoint={args.checkpoint}")
    print(f"env_id={args.env_id}")
    print(f"episodes={args.episodes}")
    print(f"spike_steps={args.spike_steps}")
    print(f"mean_spiking_return={stats['mean_spiking_return']:.2f}")
    print(f"std_spiking_return={stats['std_spiking_return']:.2f}")
    print(f"action_agreement={stats['action_agreement']:.3f}")
    print(f"decisions={int(stats['decisions'])}")


if __name__ == "__main__":
    main()
