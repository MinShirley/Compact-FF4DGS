"""Optical-flow colouring with a fixed magnitude range (comparable across images)."""
import numpy as np
import torch
from torchvision.utils import flow_to_image


def colorize_fixed(flow, magnitude_px=20.):
    """Middlebury colours with fixed magnitude: zero is white; >=range is saturated.

    `flow` is [N, 2, H, W] or [2, H, W] in pixels; returns uint8 [N, 3, H, W] on the CPU."""
    if magnitude_px <= 0 or not np.isfinite(magnitude_px):
        raise ValueError("flow colour range must be positive and finite")
    flow = flow.detach().float().cpu()
    if flow.ndim == 3:
        flow = flow[None]
    norm = flow.square().sum(1, keepdim=True).sqrt()
    clipped = flow * (magnitude_px / norm.clamp_min(magnitude_px))
    # A sentinel column fixes the public torchvision helper's global normalization.
    sentinel = flow.new_zeros(*flow.shape[:-1], 1)
    sentinel[:, 0, 0, 0] = magnitude_px
    return flow_to_image(torch.cat((clipped, sentinel), -1))[..., :-1]
