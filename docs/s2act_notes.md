# S2Act Notes

S2Act trains a policy as a rate-based network first, then converts the trained actor to a spiking form for deployment. This starter project implements the training-side idea and a simple local spiking approximation.

## What This Code Implements

- PPO actor-critic training in PyTorch.
- A compact MLP actor-critic with two hidden layers of 64 units.
- `SoftReLLIF`, a smooth non-negative activation shaped like ReLU and parameterized with the paper's starter LIF constants.
- A categorical actor for discrete CartPole actions.
- A critic that predicts scalar state value.
- An approximate spiking inference script that compares rate-policy actions with sampled spike-rate actions.

## What This Code Does Not Implement Yet

- Loihi or NengoLoihi deployment.
- The paper's capture-the-flag environment.
- The paper's parking environment.
- Hardware quantization, thermal drift handling, or current-range tuning.

## Why CartPole First

CartPole is not the final research task. It is a fast sanity check. If PPO and the SoftReLLIF actor can solve CartPole, the project has a working training loop, checkpoint format, evaluation path, and debugging baseline before moving to harder environments.
