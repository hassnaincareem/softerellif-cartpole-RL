#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import torch

from src.s2act.activations import SoftReLLIF
from src.s2act.networks import ActorCritic

activation = SoftReLLIF()
x = torch.linspace(-1.0, 1.0, 17, requires_grad=True)
y = activation(x)
assert torch.isfinite(y).all(), "SoftReLLIF produced non-finite outputs"
assert (y >= 0).all(), "SoftReLLIF produced negative outputs"
y.sum().backward()
assert torch.isfinite(x.grad).all(), "SoftReLLIF produced non-finite gradients"

agent = ActorCritic(obs_dim=4, action_dim=2)
obs = torch.zeros((3, 4))
logits = agent.logits(obs)
value = agent.value(obs)
assert logits.shape == (3, 2), logits.shape
assert value.shape == (3, 1), value.shape
print("unit checks passed")
PY

python -m src.s2act.train \
  --env-id CartPole-v1 \
  --total-timesteps 2048 \
  --num-envs 4 \
  --num-steps 64 \
  --minibatch-size 128 \
  --eval-interval 2048 \
  --eval-episodes 2 \
  --seed 123 \
  --device cpu \
  --run-dir outputs/runs/smoke \
  --checkpoint-path outputs/checkpoints/smoke/s2act_cartpole.pt \
  --latest-checkpoint-path outputs/checkpoints/smoke/s2act_cartpole_latest.pt

python -m src.s2act.evaluate \
  --checkpoint outputs/checkpoints/smoke/s2act_cartpole.pt \
  --env-id CartPole-v1 \
  --episodes 2 \
  --seed 456 \
  --device cpu

python -m src.s2act.spiking_inference \
  --checkpoint outputs/checkpoints/smoke/s2act_cartpole.pt \
  --env-id CartPole-v1 \
  --episodes 2 \
  --seed 789 \
  --device cpu \
  --spike-steps 10
