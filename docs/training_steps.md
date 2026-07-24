# Training Steps

## 1. Install

```bash
cd /Users/romaisakarimsoomro/Desktop/sproj
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run A Tiny Check

```bash
bash scripts/smoke_test.sh
```

This should finish quickly and create a checkpoint under `outputs/checkpoints/smoke/`.

## 3. Train CartPole

```bash
bash scripts/train_cartpole.sh
```

The default run uses:

- environment: `CartPole-v1`
- timesteps: `200000`
- parallel envs: `8`
- rollout length: `128`
- PPO epochs per rollout: `4`
- learning rate: `3e-4`

## 4. Evaluate

```bash
bash scripts/eval_cartpole.sh
```

## 5. Inspect Metrics

Open:

```text
outputs/runs/cartpole_s2act/metrics.csv
```

Useful columns:

- `global_step`
- `mean_return_20`
- `eval_mean_return`
- `policy_loss`
- `value_loss`
- `entropy`
- `approx_kl`

## 6. Spiking Approximation Check

```bash
python -m src.s2act.spiking_inference \
  --checkpoint outputs/checkpoints/s2act_cartpole.pt \
  --env-id CartPole-v1 \
  --episodes 20 \
  --spike-steps 50
```

This is a local approximation only. It samples hidden-layer spike activity from the trained rate activations and reports action agreement with the rate actor plus average spiking-policy return.

## 7. Watch The Live Architecture

```bash
bash scripts/watch_architecture.sh
```

Controls:

- `space`: pause/resume
- `r`: reset episode
- `q` or `esc`: quit
