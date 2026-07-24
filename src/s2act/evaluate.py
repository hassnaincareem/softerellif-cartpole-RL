from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .networks import ActorCritic


def load_agent(checkpoint_path: str | Path, device: torch.device) -> tuple[ActorCritic, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    agent = ActorCritic(
        obs_dim=checkpoint["obs_dim"],
        action_dim=checkpoint["action_dim"],
        hidden_sizes=checkpoint.get("hidden_sizes", (64, 64)),
    ).to(device)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.eval()
    return agent, checkpoint


@torch.no_grad()
def evaluate_agent(
    agent: ActorCritic,
    env_id: str,
    episodes: int,
    device: torch.device,
    seed: int = 0,
    render: bool = False,
) -> tuple[float, float, list[float]]:
    env = gym.make(env_id, render_mode="human" if render else None)
    returns: list[float] = []

    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        episode_return = 0.0

        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = int(agent.deterministic_action(obs_tensor).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_return += float(reward)

        returns.append(episode_return)

    env.close()
    return float(np.mean(returns)), float(np.std(returns)), returns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained S2Act CartPole actor.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/s2act_cartpole.pt")
    parser.add_argument("--env-id", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--render", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    agent, checkpoint = load_agent(args.checkpoint, device)
    env_id = args.env_id or checkpoint.get("env_id", "CartPole-v1")
    mean_return, std_return, _ = evaluate_agent(
        agent=agent,
        env_id=env_id,
        episodes=args.episodes,
        device=device,
        seed=args.seed,
        render=args.render,
    )
    print(f"checkpoint={args.checkpoint}")
    print(f"env_id={env_id}")
    print(f"episodes={args.episodes}")
    print(f"mean_return={mean_return:.2f}")
    print(f"std_return={std_return:.2f}")


if __name__ == "__main__":
    main()
