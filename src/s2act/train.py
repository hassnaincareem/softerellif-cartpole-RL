from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .config import TrainConfig
from .evaluate import evaluate_agent
from .networks import ActorCritic
from .ppo import compute_gae, ppo_update
from .rollout import RolloutBuffer


def parse_args() -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train S2Act-style PPO on Gymnasium.")
    parser.add_argument("--env-id", default=defaults.env_id)
    parser.add_argument("--total-timesteps", type=int, default=defaults.total_timesteps)
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--num-steps", type=int, default=defaults.num_steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--gae-lambda", type=float, default=defaults.gae_lambda)
    parser.add_argument("--clip-coef", type=float, default=defaults.clip_coef)
    parser.add_argument("--update-epochs", type=int, default=defaults.update_epochs)
    parser.add_argument("--minibatch-size", type=int, default=defaults.minibatch_size)
    parser.add_argument("--entropy-coef", type=float, default=defaults.entropy_coef)
    parser.add_argument("--value-coef", type=float, default=defaults.value_coef)
    parser.add_argument("--max-grad-norm", type=float, default=defaults.max_grad_norm)
    parser.add_argument("--target-kl", type=float, default=defaults.target_kl)
    parser.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    parser.add_argument("--eval-episodes", type=int, default=defaults.eval_episodes)
    parser.add_argument("--log-interval", type=int, default=defaults.log_interval)
    parser.add_argument("--run-dir", default=defaults.run_dir)
    parser.add_argument("--checkpoint-path", default=defaults.checkpoint_path)
    parser.add_argument("--latest-checkpoint-path", default=defaults.latest_checkpoint_path)
    parser.add_argument("--hidden-size", type=int, default=defaults.hidden_size)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def make_env(env_id: str, seed: int, idx: int):
    def thunk():
        env = gym.make(env_id)
        env.action_space.seed(seed + idx)
        return env

    return thunk


def save_checkpoint(
    path: str | Path,
    agent: ActorCritic,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    obs_dim: int,
    action_dim: int,
    global_step: int,
    eval_mean_return: float | None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden_sizes": agent.hidden_sizes,
            "env_id": config.env_id,
            "global_step": global_step,
            "eval_mean_return": eval_mean_return,
        },
        path,
    )


def append_metrics(metrics_path: Path, row: dict[str, float | int | str]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not metrics_path.exists()
    with metrics_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    config = parse_args()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device(config.device)
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.json").open("w") as f:
        json.dump(asdict(config), f, indent=2)

    envs = gym.vector.SyncVectorEnv(
        [make_env(config.env_id, config.seed, i) for i in range(config.num_envs)]
    )
    if len(envs.single_observation_space.shape) != 1:
        raise ValueError("This starter expects a flat 1D observation space.")
    if not isinstance(envs.single_action_space, gym.spaces.Discrete):
        raise ValueError("This starter expects a discrete action space.")

    obs_dim = int(np.prod(envs.single_observation_space.shape))
    action_dim = int(envs.single_action_space.n)
    agent = ActorCritic(obs_dim, action_dim, hidden_sizes=(config.hidden_size, config.hidden_size)).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate, eps=1e-5)

    batch_size = config.num_envs * config.num_steps
    if batch_size % config.minibatch_size != 0:
        raise ValueError("num_envs * num_steps must be divisible by minibatch_size.")
    num_updates = max(1, math.ceil(config.total_timesteps / batch_size))

    next_obs, _ = envs.reset(seed=config.seed)
    next_done = np.zeros(config.num_envs, dtype=np.float32)
    episode_returns = np.zeros(config.num_envs, dtype=np.float32)
    episode_lengths = np.zeros(config.num_envs, dtype=np.int32)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []

    global_step = 0
    best_eval_return = float("-inf")
    start_time = time.time()
    metrics_path = run_dir / "metrics.csv"

    for update in range(1, num_updates + 1):
        buffer = RolloutBuffer.create(config.num_steps, config.num_envs, obs_dim, device)

        for step in range(config.num_steps):
            global_step += config.num_envs
            obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            done_tensor = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            buffer.obs[step] = obs_tensor

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs_tensor)

            next_obs, reward, terminated, truncated, _ = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)

            buffer.actions[step] = action
            buffer.logprobs[step] = logprob
            buffer.rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)
            buffer.dones[step] = torch.as_tensor(done, dtype=torch.float32, device=device)
            buffer.values[step] = value

            episode_returns += reward
            episode_lengths += 1
            for env_idx, is_done in enumerate(done):
                if is_done:
                    completed_returns.append(float(episode_returns[env_idx]))
                    completed_lengths.append(int(episode_lengths[env_idx]))
                    episode_returns[env_idx] = 0.0
                    episode_lengths[env_idx] = 0

            next_done = done.astype(np.float32)

        with torch.no_grad():
            next_obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            next_value = agent.value(next_obs_tensor).reshape(1, -1).squeeze(0)
            next_done_tensor = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            advantages, returns = compute_gae(
                buffer=buffer,
                next_value=next_value,
                next_done=next_done_tensor,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )

        stats = ppo_update(agent, optimizer, buffer, advantages, returns, config)
        save_checkpoint(
            config.latest_checkpoint_path,
            agent,
            optimizer,
            config,
            obs_dim,
            action_dim,
            global_step,
            None,
        )

        eval_mean_return = None
        if global_step % config.eval_interval < batch_size or update == num_updates:
            eval_mean_return, eval_std_return, _ = evaluate_agent(
                agent=agent,
                env_id=config.env_id,
                episodes=config.eval_episodes,
                device=device,
                seed=config.seed + 10_000 + update,
            )
            if eval_mean_return > best_eval_return:
                best_eval_return = eval_mean_return
                save_checkpoint(
                    config.checkpoint_path,
                    agent,
                    optimizer,
                    config,
                    obs_dim,
                    action_dim,
                    global_step,
                    eval_mean_return,
                )
        else:
            eval_std_return = None

        mean_return_20 = float(np.mean(completed_returns[-20:])) if completed_returns else 0.0
        mean_length_20 = float(np.mean(completed_lengths[-20:])) if completed_lengths else 0.0
        sps = int(global_step / max(time.time() - start_time, 1e-9))

        row = {
            "update": update,
            "global_step": global_step,
            "sps": sps,
            "mean_return_20": mean_return_20,
            "mean_length_20": mean_length_20,
            "eval_mean_return": "" if eval_mean_return is None else round(eval_mean_return, 4),
            "eval_std_return": "" if eval_std_return is None else round(eval_std_return, 4),
            "policy_loss": round(stats.policy_loss, 6),
            "value_loss": round(stats.value_loss, 6),
            "entropy": round(stats.entropy, 6),
            "approx_kl": round(stats.approx_kl, 6),
            "clip_fraction": round(stats.clip_fraction, 6),
        }
        append_metrics(metrics_path, row)

        if update % config.log_interval == 0:
            eval_msg = "" if eval_mean_return is None else f" eval={eval_mean_return:.1f}"
            print(
                f"update={update}/{num_updates} step={global_step} "
                f"return20={mean_return_20:.1f}{eval_msg} "
                f"policy_loss={stats.policy_loss:.4f} value_loss={stats.value_loss:.4f} sps={sps}",
                flush=True,
            )

        if not np.isfinite(stats.policy_loss) or not np.isfinite(stats.value_loss):
            raise FloatingPointError("Training produced a non-finite loss.")

    if best_eval_return == float("-inf"):
        save_checkpoint(
            config.checkpoint_path,
            agent,
            optimizer,
            config,
            obs_dim,
            action_dim,
            global_step,
            None,
        )

    envs.close()
    print(f"training complete: global_step={global_step}")
    print(f"best_checkpoint={config.checkpoint_path}")
    print(f"latest_checkpoint={config.latest_checkpoint_path}")
    print(f"metrics={metrics_path}")


if __name__ == "__main__":
    main()
