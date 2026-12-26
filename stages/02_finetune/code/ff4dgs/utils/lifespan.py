"""Opt-in temporal-radius constraints; covariance activation stays in GaussianAdapter."""
import math

import torch
from torch import Tensor


def bounded_lifespan_radius(
    signed_radius: Tensor, dt: Tensor, min_ratio: float, k: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Soft-bound the legacy radius multiplier in log space, with gradients to channel 8.

    `dt` is the mean forward/backward interval, broadcastable to `signed_radius`.
    The log-space slope is one at the geometric midpoint; initialization is approximate.
    """
    lo, hi = math.log(min_ratio), math.log(k)
    width, mid = hi - lo, (lo + hi) / 2
    with torch.autocast(signed_radius.device.type, enabled=False):
        d = dt.float().clamp_min(1e-8)
        ratio = (signed_radius.float().abs() / d).clamp_min(torch.finfo(torch.float32).tiny)
        probability = torch.sigmoid(4 * (ratio.log() - mid) / width)
        radius = d * torch.exp(lo + width * probability)
        # Roundoff at saturated endpoints must not move the result outside the bounds.
        radius = radius.clamp(min=min_ratio * d, max=k * d)
    stats = {
        "near_upper_ratio": (probability.detach() > 0.95).float().mean(),
        "near_lower_ratio": (probability.detach() < 0.05).float().mean(),
    }
    return radius, stats


def log_lifespan_radius(z: Tensor, dt: Tensor, min_ratio: float, k: float) -> Tensor:
    """r = dt * exp(z) with z straight-through clamped to [ln min_ratio, ln k]: the forward radius stays
    in [min_ratio*dt, k*dt], the backward slope d ln r / d z is one everywhere (also outside)."""
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        z_st = z + (z.clamp(math.log(min_ratio), math.log(k)) - z).detach()
        return dt.float() * torch.exp(z_st)


def log_lifespan_excess(z: Tensor, min_ratio: float, k: float) -> Tensor:
    """Distance of z = ln(r/dt) outside [ln min_ratio, ln k] (zero inside), for the barrier loss."""
    z = z.float()
    return (z - math.log(k)).clamp_min(0) + (math.log(min_ratio) - z).clamp_min(0)


def motion_limited_radius(
    radius: Tensor, scales: Tensor, velocity_fwd: Tensor, velocity_bwd: Tensor, tolerance: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Harmonic soft-min with tolerance * max(world scale) / max(speed).

    Velocity and scale carry no gradient through this constraint. Algebraically evaluating
    r / (1 + r*v/(c*s)) avoids a division by zero and is exactly identity for zero speed.
    The motion constraint takes precedence over the bounded-mode minimum radius.
    """
    with torch.autocast(radius.device.type, enabled=False):
        r = radius.float().abs()
        speed = torch.maximum(velocity_fwd.detach().float().norm(dim=-1),
                              velocity_bwd.detach().float().norm(dim=-1))
        scale = scales.detach().float().amax(dim=-1)
        budget = (tolerance * scale).clamp_min(torch.finfo(torch.float32).tiny)
        ratio = r * speed / budget
        limited = r / (1 + ratio)
    return limited, {"motion_cap_active_ratio": (ratio > 1).float().mean().detach()}


def opacity_limited_radius(
    radius: Tensor, opacity: Tensor, length: float, gamma: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Harmonic soft-min with an opacity-dependent radius `length * opacity**gamma`.

    Long life must be paid for with opacity: an opaque GS may keep a radius up to ~`length`
    (chunk-local time, i.e. chunk lengths), a faint one only proportionally less, so thin
    long-lived layers cannot pile up across many chunks. `r / (1 + r / R_op)` is identity
    for R_op -> inf and approaches R_op for r >> R_op. Opacity carries no gradient here.
    """
    with torch.autocast(radius.device.type, enabled=False):
        r = radius.float().abs()
        cap = (length * opacity.detach().float().clamp(0, 1) ** gamma).clamp_min(torch.finfo(torch.float32).tiny)
        ratio = r / cap
        limited = r / (1 + ratio)
    return limited, {"opacity_cap_active_ratio": (ratio > 1).float().mean().detach()}


def log_offset_radius(
    radius: Tensor, interval: Tensor, opacity: Tensor | None, gamma: float,
    scales: Tensor | None, velocity_fwd: Tensor | None, velocity_bwd: Tensor | None, tolerance: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Opacity and motion couplings as detached multiplicative factors (offsets of ln r):

        r <- r * opacity**gamma / (1 + interval * speed / (tolerance * max scale))

    Unlike the harmonic caps the factors do not depend on r, so d ln r_out / d ln r = 1 always
    (no saturation behind a cap). Motion is measured per context interval (dt-aware). A factor is
    skipped when its parameter is off (gamma <= 0 / tolerance <= 0)."""
    with torch.autocast(radius.device.type, enabled=False):
        r = radius.float().abs()
        log_factor = torch.zeros_like(r)
        stats = {}
        if opacity is not None and gamma > 0:
            log_op = gamma * opacity.detach().float().clamp_min(1e-6).log()
            log_factor = log_factor + log_op
            stats["opacity_log_factor_mean"] = log_op.mean().detach()
        if velocity_fwd is not None and tolerance > 0:
            speed = torch.maximum(velocity_fwd.detach().float().norm(dim=-1),
                                  velocity_bwd.detach().float().norm(dim=-1))
            scale = scales.detach().float().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
            moved = interval.float() * speed / (tolerance * scale)   # sizes moved per interval / c
            log_mo = -torch.log1p(moved)
            log_factor = log_factor + log_mo
            stats["motion_log_factor_mean"] = log_mo.mean().detach()
            stats["motion_cap_active_ratio"] = (moved > 1).float().mean().detach()
        return r * torch.exp(log_factor), stats
