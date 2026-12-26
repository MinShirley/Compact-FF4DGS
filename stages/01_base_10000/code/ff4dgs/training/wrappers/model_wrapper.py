"""Lightning wrapper that wires together the model, losses, optimizer, and metrics."""

import re
from typing import cast

import torch
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn

from ff4dgs.utils.step_tracker import StepTracker
from ff4dgs.model.nopo4d import NoPo4D
from ff4dgs.training.config import TrainCfg
from ff4dgs.training.distillation.distillation import DistillationManager
from ff4dgs.training.losses.computer import LossComputer
from ff4dgs.training.losses.distill import DistillLoss
from ff4dgs.training.logger.metrics_logger import MetricsLogger
from ff4dgs.training.optimizer import build_optimizer_and_scheduler, OptimizerCfg
from ff4dgs.training.wrappers.training_wrapper import TrainingMixin
from ff4dgs.training.wrappers.validation_wrapper import ValidationMixin


def _apply_selective_freezing(module: nn.Module, freeze_module_regex: list[str] | None) -> None:
    """Freeze encoder params matching any regex, but always keep distillation params trainable."""
    if not freeze_module_regex:
        return
    patterns = [re.compile(r) for r in freeze_module_regex]
    for name, param in module.named_parameters():
        if "distill" not in name and any(p.search(name) for p in patterns):
            param.requires_grad = False


# Gradient-clipping groups: first match wins, everything else is "other", so every parameter is in
# exactly one group.
_GRAD_CLIP_RULES = (
    ("backbone", re.compile(r"(^|\.)encoder\.backbone\.")),
    ("appearance", re.compile(r"appearance_tower")),
    ("motion", re.compile(r"motion_backbone_blocks|motion_encoder|velocity_head")),
)
GRAD_CLIP_GROUPS = ("backbone", "appearance", "motion", "other")


def grad_clip_group(param_name: str) -> str:
    for group, pattern in _GRAD_CLIP_RULES:
        if pattern.search(param_name):
            return group
    return "other"


class ModelWrapper(TrainingMixin, ValidationMixin, LightningModule):
    logger: WandbLogger | None
    trainer: Trainer
    model: NoPo4D
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        train_cfg: TrainCfg,
        model: NoPo4D,
        losses: list[nn.Module],
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker
        self.model = model
        # Freeze encoder params as configured
        _apply_selective_freezing(self.model.encoder, self.train_cfg.freeze_module_regex)

        limits = self.train_cfg.module_grad_clip
        if limits and (set(limits) != set(GRAD_CLIP_GROUPS) or any(v <= 0 for v in limits.values())):
            raise ValueError(f"train.module_grad_clip needs a positive max norm for exactly {GRAD_CLIP_GROUPS}, "
                             f"got {dict(limits)}")

        # Build losses and loss computer
        self.losses = nn.ModuleList(losses)
        self.loss_computer = LossComputer(self.losses, self.train_cfg)

        # Build distillation manager
        has_distill = any(isinstance(l, DistillLoss) for l in self.losses)
        self.distill_manager = DistillationManager(self.model.encoder.cfg) if has_distill else None
        if self.train_cfg.pose_condition_prob > 0 and not self._teacher_conditioning_enabled():
            print("train.pose_condition_prob ignored: no distill teacher or fixed_anchor_pose; "
                  "the student runs pose-free", flush=True)

        # Build metrics logger for logging validation metrics and visualizations
        self.metrics_logger = MetricsLogger()

        trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
        print("Trainable parameters:\n" + "\n".join(f"  {n}" for n in trainable))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return cast(OptimizerLRScheduler, build_optimizer_and_scheduler(self, self.optimizer_cfg))

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None) -> None:
        """Global clipping (Lightning default) or, with train.module_grad_clip, one norm per group."""
        limits = self.train_cfg.module_grad_clip
        if not limits:
            self.clip_gradients(optimizer, gradient_clip_val=gradient_clip_val,
                                gradient_clip_algorithm=gradient_clip_algorithm)
            return
        groups: dict[str, list[nn.Parameter]] = {}
        for name, param in self.named_parameters():
            if param.grad is not None:
                groups.setdefault(grad_clip_group(name), []).append(param)
        for group, params in groups.items():
            max_norm = float(limits[group])
            try:
                pre = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
            except RuntimeError as error:
                raise RuntimeError(f"non-finite gradient in clip group '{group}' at step {self.global_step}") from error
            self.log(f"grad_clip/{group}_pre", pre)
            self.log(f"grad_clip/{group}_post", pre.clamp(max=max_norm))
