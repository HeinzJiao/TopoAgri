#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Linear independent Conditional Flow Matching utilities.

The module constructs straight noise-to-data paths, computes velocity losses,
and integrates learned velocity fields with fixed-step Euler or Heun solvers.
It has no dependency on external flow-matching or ODE packages.
"""

import torch
import torch.nn.functional as F


def expand_time_like(t, x):
    """Reshape batch times for broadcasting over a state tensor."""
    return t.reshape(-1, *([1] * (x.ndim - 1)))


def sample_linear_icfm_pair(x1, x0=None, t=None):
    """Sample a straight independent coupling from Gaussian noise to data."""
    if x0 is None:
        x0 = torch.randn_like(x1)
    if t is None:
        t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)

    t_state = expand_time_like(t, x1)
    x_t = (1.0 - t_state) * x0 + t_state * x1
    target_v = x1 - x0
    return x0, t, x_t, target_v


def flow_matching_loss(pred_v, target_v, loss_type="mse"):
    """Compute the configured velocity-regression loss."""
    if loss_type != "mse":
        raise ValueError(f"Unsupported flow matching loss: {loss_type}")
    return F.mse_loss(pred_v, target_v)


def euler_sample(velocity_fn, x0, steps):
    """Integrate dx/dt=v(x,t) from t=0 to t=1 with fixed-step Euler."""
    if steps <= 0:
        raise ValueError("Flow sampling steps must be positive.")

    x = x0
    dt = 1.0 / float(steps)
    for index in range(steps):
        t = x.new_full((x.shape[0],), index / float(steps))
        x = x + dt * velocity_fn(x, t)
    return x


def heun_sample(velocity_fn, x0, steps):
    """Integrate dx/dt=v(x,t) from t=0 to t=1 with fixed-step Heun."""
    if steps <= 0:
        raise ValueError("Flow sampling steps must be positive.")

    x = x0
    dt = 1.0 / float(steps)
    for index in range(steps):
        t0 = x.new_full((x.shape[0],), index / float(steps))
        t1 = x.new_full((x.shape[0],), (index + 1) / float(steps))
        v0 = velocity_fn(x, t0)
        x_euler = x + dt * v0
        v1 = velocity_fn(x_euler, t1)
        x = x + 0.5 * dt * (v0 + v1)
    return x
