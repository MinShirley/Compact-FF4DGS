"""Sparse-velocity prior (NoPo4D): weight x mean L1 norm of the forward and backward Gaussian
velocities (chunk-local or, with time_unit=global, per global timestamp unit), over the valid
(selected) Gaussians, or with pre_selection over every candidate before GS selection. Most of a scene is static; without the prior,
rendering alone leaves velocities on static Gaussians unconstrained (e.g. motion behind occluders)."""
from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor
import torch

from ff4dgs.data.types import BatchedExample
from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.model.encoder.types import EncoderOutput
from ff4dgs.model.types import Gaussians
from ff4dgs.training.losses.base import Loss


@dataclass
class LossSparseVelocityCfg:
    weight: float
    # True: every candidate before GS selection (pruned GS included); False: the selected GS.
    pre_selection: bool = False
    # chunk: velocities in chunk-local time (chunk span = 1), so the same speed counts more in longer
    # chunks; global: per global timestamp unit (v / t_span), independent of the chunk length.
    time_unit: str = "chunk"


@dataclass
class LossSparseVelocityCfgWrapper:
    sparse_velocity: LossSparseVelocityCfg


class LossSparseVelocity(Loss[LossSparseVelocityCfg, LossSparseVelocityCfgWrapper]):
    def forward(
        self,
        prediction_context: DecoderOutput,
        prediction_target: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        depth_dict: dict | None,
        global_step: int,
        warmup_steps: int = 0,
        encoder_output_context: EncoderOutput | None = None,
        distill_infos=None,
        visualization_cache: dict | None = None,
    ) -> Float[Tensor, ""]:
        if self.cfg.pre_selection and encoder_output_context is not None \
                and encoder_output_context.dense_gaussians is not None:
            gaussians = encoder_output_context.dense_gaussians
        zero = gaussians.means.sum() * 0.0
        if self.cfg.weight == 0.0 or not (gaussians.is_4d() and gaussians.ms3_fwd is not None):
            return zero
        if self.cfg.time_unit not in ("chunk", "global"):
            raise ValueError(f"unknown sparse_velocity.time_unit {self.cfg.time_unit!r}")
        vels = [v.norm(dim=-1) for v in (gaussians.ms3_fwd, gaussians.ms3_bwd) if v is not None]
        if self.cfg.time_unit == "global" and gaussians.t_span is not None:
            vels = [v / gaussians.t_span for v in vels]  # chunk-local -> global time (to_global)
        if gaussians.valid_mask is not None:
            vels = [v[gaussians.valid_mask] for v in vels]
        if not vels or not vels[0].numel():
            return zero
        return self.cfg.weight * torch.stack(vels).mean()
