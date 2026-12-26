"""Gaussians dataclass for 3D/4D Gaussian primitives."""

from dataclasses import dataclass
from typing import TypedDict

import torch
from jaxtyping import Float
from torch import Tensor

from ff4dgs.geometry.camera import angle_axis_to_quaternion, qmul
from ff4dgs.utils.temporal import compute_marginal_t


class TransformedGaussians(TypedDict):
    means:     Float[Tensor, "ts gaussian 3"]
    rotations: Float[Tensor, "ts gaussian 4"]
    opacities: Float[Tensor, "ts gaussian"]
    marginal: Float[Tensor, "ts gaussian"]      # temporal weight (opacities = base opacity x marginal)


@dataclass
class Gaussians:
    # required params for both 3D and 4D Gaussians
    means: Float[Tensor, "batch gaussian 3"]
    harmonics: Float[Tensor, "batch gaussian 3 d_sh"]
    opacities: Float[Tensor, "batch gaussian"]
    scales: Float[Tensor, "batch gaussian 3"]
    rotations: Float[Tensor, "batch gaussian 4"]

    # params for 4D Gaussians
    t: Float[Tensor, "batch gaussian"] | None = None  # temporal mean/center of 4D Gaussian
    cov_t: Float[Tensor, "batch gaussian"] | None = None  # temporal covariance (backward half if cov_t_fwd is set)
    ms3_fwd: Float[Tensor, "batch gaussian 3"] | None = None  # forward 3D motion/velocity vector
    ms3_bwd: Float[Tensor, "batch gaussian 3"] | None = None  # backward 3D motion/velocity vector
    omega_fwd: Float[Tensor, "batch gaussian 3"] | None = None  # forward angular velocity vector
    omega_bwd: Float[Tensor, "batch gaussian 3"] | None = None  # backward angular velocity vector
    opacity_sh: Float[Tensor, "batch gaussian d_sh"] | None = None  # SH coefficients for opacity
    # motion_time=chunk: t, cov_t and velocities are chunk-local (upstream NoPo4D, [0, 1] over the chunk's
    # frames). A global query time maps to local as (ts - t_origin) / t_span; None = already global.
    t_origin: Float[Tensor, "batch gaussian"] | None = None
    t_span: Float[Tensor, "batch gaussian"] | None = None
    # Split lifespans (motion_encoder.lifespan_split): forward-half temporal covariance; None = symmetric.
    cov_t_fwd: Float[Tensor, "batch gaussian"] | None = None
    # Bank-stage truncation (train.temporal_bank_truncate): global time after which the GS is gone
    # (+inf = never); and a streaming id that maps bank truncations back to stored chunks.
    t_end: Float[Tensor, "batch gaussian"] | None = None
    gs_id: Float[Tensor, "batch gaussian"] | None = None
    # Only padding for variable-size selected banks. Removed before rasterization.
    valid_mask: Tensor | None = None

    def is_4d(self) -> bool:
        """Return True if Gaussians has 4D (temporal) attributes."""
        return all(x is not None for x in (
            self.t, self.cov_t, self.ms3_fwd, self.ms3_bwd, self.omega_fwd, self.omega_bwd,
        ))

    def local_time(self, ts: Tensor) -> Tensor:
        """Global query time(s) [B, 1] or [B, G] in each Gaussian's own time unit."""
        if self.t_origin is None:
            return ts
        return (ts - self.t_origin) / self.t_span

    def marginal_t(self, ts: Tensor) -> Tensor:
        """Temporal visibility [B, G] at global time(s) ts ([B, 1] or [B, G])."""
        marginal = compute_marginal_t(self.local_time(ts), self.t, self.cov_t, self.cov_t_fwd)
        if self.t_end is not None:
            marginal = marginal * (ts <= self.t_end).to(marginal.dtype)
        return marginal

    def to_global(self) -> "Gaussians":
        """Post-process chunk-local Gaussians onto the global time axis; renders are unchanged.

        t -> t_origin + t_span t, cov_t -> t_span^2 cov_t, velocities -> v / t_span.
        """
        from dataclasses import replace
        if self.t_origin is None:
            return self
        o, s = self.t_origin, self.t_span
        per_vec = lambda v: None if v is None else v / s[..., None]
        return replace(self, t=o + s * self.t, cov_t=self.cov_t * s.square(),
                       cov_t_fwd=None if self.cov_t_fwd is None else self.cov_t_fwd * s.square(),
                       ms3_fwd=per_vec(self.ms3_fwd), ms3_bwd=per_vec(self.ms3_bwd),
                       omega_fwd=per_vec(self.omega_fwd), omega_bwd=per_vec(self.omega_bwd),
                       t_origin=None, t_span=None)

    def transform_to_target_time(
        self,
        ts: Float[Tensor, "... ts"],
        batch_idx: int,
    ) -> TransformedGaussians:
        """Transform Gaussians to target time(s) using 4D motion model.

        Args:
            ts: Target timestamp(s). Shape [T] or [1, T].
            batch_idx: Batch index to select before transformation.

        Returns:
            TransformedGaussians at the target time(s).
        """
        if not self.is_4d():
            raise ValueError("Cannot transform non-4D Gaussians to target time")

        # extract the requested batch element
        s         = slice(batch_idx, batch_idx + 1)
        means     = self.means[s].unsqueeze(1)
        rotations = self.rotations[s].unsqueeze(1)
        opacities = self.opacities[s].unsqueeze(1)
        ms3_fwd,   ms3_bwd   = self.ms3_fwd[s].unsqueeze(1),   self.ms3_bwd[s].unsqueeze(1)
        omega_fwd, omega_bwd = self.omega_fwd[s].unsqueeze(1), self.omega_bwd[s].unsqueeze(1)
        t,         cov_t     = self.t[s].unsqueeze(1),         self.cov_t[s].unsqueeze(1)
        cov_t_fwd = None if self.cov_t_fwd is None else self.cov_t_fwd[s].unsqueeze(1)

        # compute signed time delta (in each Gaussian's own chunk-local unit when it has one)
        ts      = ts.to(means.device).reshape(1, -1, 1)
        alive   = None if self.t_end is None else (ts <= self.t_end[s].unsqueeze(1))
        if self.t_origin is not None:
            ts = (ts - self.t_origin[s].unsqueeze(1)) / self.t_span[s].unsqueeze(1)
        delta_t = (ts - t).unsqueeze(-1)

        # determine forward vs backward motion based on sign of time delta
        fwd     = delta_t >= 0
        ms3     = torch.where(fwd, ms3_fwd, ms3_bwd)
        omega   = torch.where(fwd, omega_fwd, omega_bwd)

        # apply motion model to position, rotation, and opacity
        new_means     = means + ms3 * torch.abs(delta_t)
        new_rotations = qmul(rotations, angle_axis_to_quaternion(omega * torch.abs(delta_t)))
        marginal = compute_marginal_t(ts, t, cov_t, cov_t_fwd)
        if alive is not None:
            marginal = marginal * alive.to(marginal.dtype)
        new_opacities = opacities * marginal

        return TransformedGaussians(
            means=new_means.squeeze(0),
            rotations=new_rotations.squeeze(0),
            opacities=new_opacities.squeeze(0),
            marginal=marginal.expand_as(new_opacities).squeeze(0),
        )
