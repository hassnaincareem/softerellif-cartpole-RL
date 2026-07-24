#!/usr/bin/env bash
set -euo pipefail

python -m src.s2act.evaluate \
  --checkpoint outputs/checkpoints/s2act_cartpole.pt \
  --env-id CartPole-v1 \
  --episodes 20 \
  --seed 1000 \
  --device cpu

python -m src.s2act.spiking_inference \
  --checkpoint outputs/checkpoints/s2act_cartpole.pt \
  --env-id CartPole-v1 \
  --episodes 20 \
  --seed 2000 \
  --device cpu \
  --spike-steps 50
