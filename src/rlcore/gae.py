"""Generalized advantage estimation for aligned, time-major transitions."""

import torch
from torch import Tensor


@torch.no_grad()
def generalized_advantage_estimate(
    rewards: Tensor,
    values: Tensor,
    successor_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    valid: Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Return detached advantages and value targets in raw reward units.

    All inputs have shape (time, ...) and share a device. Numeric inputs
    share a float32 or float64 dtype. Flags are boolean. Each trailing index
    identifies an independent trajectory.

    A valid, nonterminal transition requires a finite actual successor value.
    At truncation, supply the value of the final observation before any reset.
    Values at invalid rows and successor values at terminals are ignored.
    Invalid rows return zeros and break the trace.
    """
    if rewards.ndim == 0 or rewards.shape[0] == 0:
        raise ValueError("inputs require a nonempty leading time axis")
    for name, tensor in (
        ("values", values),
        ("successor_values", successor_values),
        ("terminated", terminated),
        ("truncated", truncated),
        ("valid", valid),
    ):
        if tensor.shape != rewards.shape:
            raise ValueError(f"{name} must have the same shape as rewards")
        if tensor.device != rewards.device:
            raise ValueError(f"{name} must be on the same device as rewards")

    if rewards.dtype not in (torch.float32, torch.float64) or (
        values.dtype != rewards.dtype or successor_values.dtype != rewards.dtype
    ):
        raise ValueError("rewards and values must share a float32 or float64 dtype")
    if any(flag.dtype != torch.bool for flag in (terminated, truncated, valid)):
        raise ValueError("terminated, truncated, and valid must have boolean dtype")
    if not (0.0 <= gamma <= 1.0 and 0.0 <= gae_lambda <= 1.0):
        raise ValueError("gamma and gae_lambda must be in [0, 1]")

    bootstrap = valid & ~terminated
    continue_trace = bootstrap & ~truncated
    if (valid & (~rewards.isfinite() | ~values.isfinite())).any():
        raise ValueError("valid transitions require finite rewards and current values")
    if (bootstrap & ~successor_values.isfinite()).any():
        raise ValueError("valid nonterminal transitions require finite actual successor values")

    current = torch.where(valid, values, 0.0)
    next_values = torch.where(bootstrap, successor_values, 0.0)
    deltas = torch.where(valid, rewards, 0.0) + gamma * next_values - current

    trace_weight = gamma * gae_lambda
    advantages = torch.empty_like(rewards)
    next_advantage = torch.zeros_like(rewards[0])
    for time in reversed(range(rewards.shape[0])):
        trace = torch.where(continue_trace[time], next_advantage, 0.0)
        next_advantage = deltas[time] + trace_weight * trace
        advantages[time] = next_advantage
    return advantages, advantages + current
