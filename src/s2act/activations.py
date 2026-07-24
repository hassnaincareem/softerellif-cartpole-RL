from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SoftReLLIF(nn.Module):
    """Smooth ReLU-like rate activation inspired by shaped LIF neurons.

    The paper shapes rate-based LIF responses to behave like ReLU during
    training. For this starter implementation, we keep the LIF constants
    explicit and use a numerically stable softplus as the trainable-network
    activation. It is non-negative, differentiable, and close to ReLU when
    gamma is small.
    """

    def __init__(
        self,
        cm: float = 1.0,
        tau_m: float = 1.0,
        v0: float = 0.0,
        v_reset: float = 0.0,
        tau_ref: float = 0.0,
        gamma: float = 0.003,
        activity_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.cm = cm
        self.tau_m = tau_m
        self.v0 = v0
        self.v_reset = v_reset
        self.tau_ref = tau_ref
        self.gamma = gamma
        self.activity_scale = activity_scale

    def forward(self, input_current: torch.Tensor) -> torch.Tensor:
        return self.activity_scale * self.gamma * F.softplus(input_current / self.gamma)
