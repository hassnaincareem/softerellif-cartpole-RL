#!/usr/bin/env bash
set -euo pipefail

python -m src.s2act.live_architecture \
  --checkpoint outputs/checkpoints/s2act_cartpole.pt \
  --env-id CartPole-v1 \
  --seed 42 \
  --device cpu \
  --fps 30 \
  --spike-steps 50
