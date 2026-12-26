"""Loss computation utilities for model training."""

import torch
from torch import nn, Tensor

from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.model.encoder.types import EncoderOutput
from ff4dgs.training.distillation.types import DistillationOutput
from ff4dgs.model.types import Gaussians
from ff4dgs.data.types import BatchedExample
from ff4dgs.training.config import TrainCfg
from ff4dgs.training.losses.distill import DistillLoss
from ff4dgs.training.losses.camera import LossCamera


class LossComputer:
    """Handles computation of all training losses."""

    def __init__(
        self,
        losses: nn.ModuleList,
        train_cfg: TrainCfg,
    ) -> None:
        self.losses = losses
        self.train_cfg = train_cfg

    def compute_total_loss(
        self,
        output_context: DecoderOutput,
        output_target: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        depth_dict: dict,
        distill_infos: DistillationOutput | None,
        encoder_output_context: EncoderOutput | None,
        logger_fn,
        global_step: int,
        collect_visualizations: bool = True,
    ) -> tuple[Tensor, dict]:
        """Compute and log all training losses.

        Returns:
            Tuple of (total loss tensor, visualization cache dict).
        """
        # Every loss sees the live (not detached) encoder output, so the losses reach the geometry.
        context_depth = encoder_output_context.depth if encoder_output_context is not None else depth_dict
        device = output_target.color.device
        total_loss = torch.tensor(0.0, device=device)
        visualization_cache: dict | None = {} if collect_visualizations else None

        with torch.autocast("cuda", enabled=False):
            for loss_fn in self.losses:
                if isinstance(loss_fn, DistillLoss):
                    if distill_infos is not None and output_context.depth is not None and encoder_output_context is not None:
                        loss_dict = loss_fn(distill_infos, encoder_output_context, output_context.depth, batch)
                        # DistillLoss returns a dict of sub-losses; log each and accumulate the combined one.
                        for suffix, key in (("distill", "loss_distill"), ("pose", "loss_pose"),
                                            ("depth", "loss_depth"), ("normal", "loss_normal")):
                            logger_fn(f"loss/distill_{suffix}" if suffix != "distill" else "loss/distill", loss_dict[key])
                        total_loss = total_loss + loss_dict["loss_distill"]
                elif isinstance(loss_fn, LossCamera):
                    # Dataset-camera supervision of every per-frame camera-head prediction.
                    if not loss_fn.active:
                        logger_fn("loss/camera", torch.tensor(0.0, device=device))
                        continue
                    terms = loss_fn.terms(encoder_output_context, batch["context"],
                                          int(batch["num_cameras"][0]), batch.get("num_chunks"))
                    for key, value in terms.items():
                        logger_fn(key, value)
                    total_loss = total_loss + terms["loss/camera"]
                else:
                    loss = loss_fn(
                        output_context, output_target, batch, gaussians, context_depth,
                        global_step, warmup_steps=self.train_cfg.warmup_steps_regularization,
                        encoder_output_context=encoder_output_context,
                        distill_infos=distill_infos,
                        visualization_cache=visualization_cache,
                    )
                    logger_fn(f"loss/{loss_fn.name}", loss)
                    total_loss = total_loss + loss

        logger_fn("loss/total", total_loss)
        return total_loss, visualization_cache or {}
