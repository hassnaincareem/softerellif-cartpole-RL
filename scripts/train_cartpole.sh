#!/usr/bin/env bash
set -euo pipefail

python -m src.s2act.train \
  --env-id CartPole-v1 \
  --total-timesteps 200000 \
  --num-envs 8 \
  --num-steps 128 \
  --seed 0 \
  --device cpu \
  --run-dir outputs/runs/cartpole_s2act \
  --checkpoint-path outputs/checkpoints/s2act_cartpole.pt \
  --latest-checkpoint-path outputs/checkpoints/s2act_cartpole_latest.pt
