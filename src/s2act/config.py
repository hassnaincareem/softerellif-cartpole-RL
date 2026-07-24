from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    env_id: str = "CartPole-v1"
    total_timesteps: int = 200_000
    num_envs: int = 8
    num_steps: int = 128
    seed: int = 0
    device: str = "cpu"
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    update_epochs: int = 4
    minibatch_size: int = 256
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    eval_interval: int = 10_000
    eval_episodes: int = 20
    log_interval: int = 1
    run_dir: str = "outputs/runs/cartpole_s2act"
    checkpoint_path: str = "outputs/checkpoints/s2act_cartpole.pt"
    latest_checkpoint_path: str = "outputs/checkpoints/s2act_cartpole_latest.pt"
    hidden_size: int = 64
