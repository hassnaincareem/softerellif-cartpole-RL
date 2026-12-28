# SoftReLLIF CartPole

A PPO agent whose neurons behave like smooth spiking neurons, trained on CartPole.

Spiking networks are hard to train directly because a spike has no useful gradient. This project trains the policy with SoftReLLIF, a smooth activation modelled on a spiking neuron's firing rate, then replaces the activations with sampled spikes to see how well the policy survives.

## Results

The saved checkpoint over 20 CartPole-v1 episodes each, where 500 is the maximum score:

| Policy | Mean return | Standard deviation |
|---|---:|---:|
| Smooth (rate) policy | 409 | 72 |
| Spiking approximation, 50 steps | 427 | 109 |

The two policies pick the same action 77% of the time. They were scored on different seeds, so the gap between them is not a real improvement.

## Run it

```sh
pip install -r requirements.txt
bash scripts/eval_cartpole.sh        # the numbers above
bash scripts/train_cartpole.sh       # 200,000 steps from scratch
bash scripts/watch_architecture.sh   # watch the network while it plays
```

The spiking version is a local approximation. It does not run on neuromorphic hardware. See [`docs/s2act_notes.md`](docs/s2act_notes.md) for what is and isn't implemented, and [`docs/training_steps.md`](docs/training_steps.md) for the training settings.
