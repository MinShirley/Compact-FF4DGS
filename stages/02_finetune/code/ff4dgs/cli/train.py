"""Training entry point for NoPo4D. Configures logging, checkpointing, and the Lightning Trainer, then launches training."""

import os
import random
import sys
import warnings
import numpy as np

# Make project root importable when running this script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

from pathlib import Path

import hydra
import torch
import wandb
from jaxtyping import install_import_hook
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

from ff4dgs.model import get_model
from ff4dgs.utils.nn import recursive_load_weights

# Enables beartype runtime type-checking for all ff4dgs.* imports inside this block.
with install_import_hook(("ff4dgs",), ("beartype", "beartype")):
    from ff4dgs.config.root import load_typed_root_config
    from ff4dgs.data.data_module import DataModule
    from ff4dgs.config.runtime import set_cfg
    from ff4dgs.training.losses import get_losses
    from ff4dgs.training.logger.local_logger import LocalLogger
    from ff4dgs.training.logger.step_timer import StepTimer
    from ff4dgs.training.logger.pipeline_timer import PipelineTimer
    from ff4dgs.training.logger.step_aligned_wandb import StepAlignedWandbLogger
    from ff4dgs.utils.step_tracker import StepTracker
    from ff4dgs.training.logger.wandb_tools import update_checkpoint_path
    from ff4dgs.training.wrappers.model_wrapper import ModelWrapper
    from ff4dgs.training.resume_lrs import RebaseRestoredLearningRates
    from ff4dgs.training.step_seed import StepSeed


def _configure_math_precision(allow_tf32: bool) -> None:
    """Configure FP32 matmuls without changing mixed precision or cuDNN policy."""
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    print(f"Math precision: matmul_tf32={torch.backends.cuda.matmul.allow_tf32}, "
          f"cudnn_tf32={torch.backends.cudnn.allow_tf32}", flush=True)


def _setup_logger(cfg_dict: DictConfig, output_dir: Path):
    """Return the logger, wall-clock timer, and W&B learning-rate monitor."""
    callbacks = [StepTimer(every_n_steps=cfg_dict.train.print_log_every_n_steps), PipelineTimer()]
    if cfg_dict.wandb.mode != "disabled":
        rewind = bool(cfg_dict.wandb.get("resume_from"))
        logger = StepAlignedWandbLogger(
            project=cfg_dict.wandb.project,
            entity=cfg_dict.wandb.get("entity", None),
            mode=cfg_dict.wandb.mode,
            # A resumed (wandb.id) or rewound run keeps its existing name.
            name=None if rewind or cfg_dict.wandb.get("id") else
            f"{cfg_dict.wandb.name} ({output_dir.parent.name}/{output_dir.name})",
            tags=cfg_dict.wandb.get("tags", None),
            # resume_from="<run id>?_step=<step>" rewinds that W&B run to the step and continues it
            # (same run and name); otherwise id/resume as usual.
            # (Lightning's own resume="allow" default must then be cleared: W&B rejects both.)
            **({"resume_from": cfg_dict.wandb.resume_from, "resume": None} if rewind else
               {"id": cfg_dict.wandb.get("id", None), "resume": cfg_dict.wandb.get("resume", "allow")}),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
        )
        callbacks.append(LearningRateMonitor("step", True))
        # Initialize through Lightning so its default step mapping is installed.
        # The logger also commits history rows at explicit optimizer steps so
        # media sliders agree with the custom axis used by scalar charts.
        experiment = logger.experiment
        if wandb.run is not None:  # wandb.run is None on ranks != 0
            experiment.define_metric("trainer/global_step")
            experiment.define_metric("*", step_metric="trainer/global_step", step_sync=True)
            experiment.log_code("ff4dgs")
    else:
        logger = LocalLogger()
    return logger, callbacks


class StepCheckpoint(ModelCheckpoint):
    """File names and the keep-latest monitor use the optimizer step being saved.

    Lightning prefers a logged "step" metric (validation logs one) over trainer.global_step, so
    a checkpoint saved at step 1000 was named after the last validation step."""

    def _monitor_candidates(self, trainer):
        candidates = super()._monitor_candidates(trainer)
        candidates["step"] = torch.tensor(trainer.global_step)
        candidates["info/global_step"] = torch.tensor(float(trainer.global_step))
        return candidates

    n3dv_evaluation = None  # ff4dgs.training.n3dv_video.N3DVVideoEvaluation, set by _setup_checkpointing

    def _save_checkpoint(self, trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        if self.n3dv_evaluation is not None:
            # after_checkpoint itself never raises from the evaluation; this guards the hook too.
            try:
                self.n3dv_evaluation.after_checkpoint(trainer, Path(filepath))
            except Exception as exc:  # noqa: BLE001
                print(f"[N3DV] WARNING: periodic evaluation hook failed: {exc!r}", flush=True)


def _setup_checkpointing(cfg, output_dir: Path) -> ModelCheckpoint:
    ckpt_callback = StepCheckpoint(
        output_dir / "checkpoints",
        every_n_train_steps=cfg.checkpointing.every_n_train_steps,
        save_top_k=cfg.checkpointing.save_top_k,
        save_weights_only=cfg.checkpointing.save_weights_only,
        monitor="info/global_step",
        mode="max",  # keep the most recent checkpoints
    )
    ckpt_callback.CHECKPOINT_EQUALS_CHAR = '_'  # avoid '=' in filenames
    if cfg.train.n3dv_video.enabled:
        from ff4dgs.training.n3dv_video import N3DVVideoEvaluation
        ckpt_callback.n3dv_evaluation = N3DVVideoEvaluation(
            cfg.train.n3dv_video, output_dir, cfg.checkpointing.every_n_train_steps)
    return ckpt_callback


def _load_model(cfg, checkpoint_path):
    model = get_model(cfg.model.encoder, cfg.model.decoder)
    if cfg.checkpointing.load_only_weights:
        print(f"Loading weights only from checkpoint: {checkpoint_path}")
        path = Path(checkpoint_path)
        if path.is_dir():
            path = path / "model.safetensors"
        if path.suffix == ".safetensors":  # e.g. the released NoPo4D weights (checkpoints/nopo4d)
            from safetensors.torch import load_file
            ckpt = load_file(str(path))
        else:
            ckpt = torch.load(str(path), map_location='cpu')
        state = ckpt.get("state_dict", ckpt)
        from ff4dgs.training.initialization import split_initialization_state
        state = split_initialization_state(model, state)
        recursive_load_weights(model, state)
        model.encoder.initialize_missing_motion_blocks(state.keys())
        del ckpt
        checkpoint_path = None  # prevent trainer.fit from also restoring optimizer/scheduler state
    return model, checkpoint_path


@hydra.main(version_base=None, config_path="../../config", config_name="main")
def train(cfg_dict: DictConfig):
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    cfg = load_typed_root_config(cfg_dict)
    _configure_math_precision(cfg.train.allow_tf32)
    set_cfg(cfg_dict)

    output_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving outputs to {output_dir}.")
    cfg.train.output_path = output_dir

    logger, callbacks = _setup_logger(cfg_dict, output_dir)
    ckpt_callback = _setup_checkpointing(cfg, output_dir)
    callbacks.append(ckpt_callback)
    if cfg.checkpointing.last_every_n_train_steps > 0:
        # Crash insurance: one rolling full-state checkpoint (resume with load=<it>, load_only_weights=false).
        last = ModelCheckpoint(output_dir / "checkpoints", filename="last", save_top_k=1, monitor=None,
                               every_n_train_steps=cfg.checkpointing.last_every_n_train_steps,
                               save_weights_only=False, enable_version_counter=False)
        callbacks.append(last)
    callbacks.append(StepSeed(cfg_dict.seed))
    if cfg.checkpointing.rebase_optimizer_lrs:
        if cfg.checkpointing.load_only_weights or cfg.checkpointing.load is None:
            raise ValueError("rebase_optimizer_lrs requires load_only_weights=false and a checkpoint")
        callbacks.append(RebaseRestoredLearningRates(cfg.optimizer, output_dir))
    checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=-1,
        accelerator="gpu",
        devices="auto",
        num_nodes=cfg.trainer.num_nodes,
        strategy="ddp_find_unused_parameters_true" if torch.cuda.device_count() > 1 else "auto",
        logger=logger,
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,  # required to use val_check_interval in steps
        enable_progress_bar=False,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        precision=cfg.trainer.precision,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        inference_mode=True,
        # DataModule already shards scene indices through its custom DistributedSampler.
        use_distributed_sampler=False,
    )
    if ckpt_callback.n3dv_evaluation is not None:
        from ff4dgs.training.n3dv_video import require_coordination
        require_coordination(trainer.world_size)
    # Construct identical random heads before separating rank-local sampling RNGs.
    torch.manual_seed(cfg_dict.seed)
    random.seed(cfg_dict.seed)
    np.random.seed(cfg_dict.seed)

    model, checkpoint_path = _load_model(cfg, checkpoint_path)
    model_wrapper = ModelWrapper(
        cfg.optimizer, cfg.train, model, get_losses(cfg.loss), step_tracker
    )
    rank_seed = cfg_dict.seed + trainer.global_rank
    torch.manual_seed(rank_seed)
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    data_module = DataModule(
        cfg.dataset, cfg.data_loader, step_tracker, global_rank=trainer.global_rank
    )

    trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)


if __name__ == "__main__":
    train()
