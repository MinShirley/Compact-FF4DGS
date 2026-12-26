"""Lifespan range barrier (model.encoder.motion_encoder.lifespan_mode=log).

weight x mean over every real frame pair of the squared distance of z = ln(r/d) outside
[ln lifespan_min_ratio, ln lifespan_k]. Zero inside the range, so it imposes no distribution shape;
it only pulls straight-through-clamped lifespans back into range (their render gradient is
unattenuated, see ff4dgs/utils/lifespan.py). The config key keeps its first name, lifespan_prior.
"""
from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor

from ff4dgs.data.types import BatchedExample
from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.model.encoder.types import EncoderOutput
from ff4dgs.model.types import Gaussians
from ff4dgs.training.losses.base import Loss


@dataclass
class LossLifespanPriorCfg:
    weight: float = 0.0
    mode: Literal["barrier"] = "barrier"


@dataclass
class LossLifespanPriorCfgWrapper:
    lifespan_prior: LossLifespanPriorCfg


class LossLifespanPrior(Loss[LossLifespanPriorCfg, LossLifespanPriorCfgWrapper]):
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
        zero = gaussians.means.sum() * 0.0
        if self.cfg.weight == 0.0:
            return zero
        if self.cfg.mode != "barrier":
            raise ValueError(f"unknown lifespan_prior mode {self.cfg.mode!r} (the log-normal prior was removed)")
        excess = getattr(encoder_output_context, "lifespan_excess", None)
        if not excess:
            raise RuntimeError("lifespan_prior barrier needs model.encoder.motion_encoder.lifespan_mode=log")
        return self.cfg.weight * (torch.cat([e.flatten() for e in excess]) ** 2).mean()
