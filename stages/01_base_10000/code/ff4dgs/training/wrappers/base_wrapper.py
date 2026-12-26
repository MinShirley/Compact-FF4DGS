"""Shared base class for TrainingMixin and ValidationMixin."""

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.loggers.wandb import WandbLogger
import wandb

from ff4dgs.data.types import BatchedExample
from ff4dgs.data.types import BatchedViews
from ff4dgs.utils.chunks import chunk_view_indices
from ff4dgs.geometry.conditioning import select_teacher_rig
from ff4dgs.utils.image import prep_image
from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.model.nopo4d import NoPo4D
from ff4dgs.training.config import TrainCfg
from ff4dgs.training.distillation.distillation import DistillationManager
from ff4dgs.training.distillation.types import DistillationOutput
from ff4dgs.training.logger.metrics_logger import MetricsLogger
from ff4dgs.training.logger.visualizer import Visualizer
from ff4dgs.training.logger.flow_monitor import FlowMonitor
from ff4dgs.training.losses.optical_flow import LossOpticalFlow
from ff4dgs.training.losses.camera import LossCamera
from ff4dgs.training.logger.media_summary import context_overview, concat_gallery, coverage_panel, target_video


class ModelWrapperBase:
    """Declares the attributes that ModelWrapper provides to both mixins and the shared batch helpers."""

    trainer: Trainer
    current_epoch: int
    global_step: int
    global_rank: int
    model: NoPo4D
    train_cfg: TrainCfg
    metrics_logger: MetricsLogger
    logger: WandbLogger | None
    distill_manager: DistillationManager | None

    def _chunks(self, batch: BatchedExample):
        """This batch's context chunks: the sampled sizes [A, N, N+1] or the configured count."""
        sizes = batch.get("chunk_sizes")
        return list(sizes[0]) if sizes else self.train_cfg.num_chunks

    def _encoder_inputs(self, views: BatchedViews, chunks=None) -> dict:
        """Time inputs (global timestamps, source frame offsets) and the chunk count; with an
        active camera loss also every chunk's raw per-frame camera-head output (`camera_raw`)."""
        inputs = {"timestamps": views["timestamp"], "temporal_frame": views["temporal_frame"],
                  "num_chunks": self.train_cfg.num_chunks if chunks is None else chunks}
        if self._camera_loss() is not None:
            inputs["return_camera_raw"] = True
        return inputs

    def _camera_loss(self) -> LossCamera | None:
        """The GT camera loss if it is in the loss list with weight > 0."""
        return next((l for l in getattr(self, "losses", []) if isinstance(l, LossCamera) and l.active), None)

    def _media_detail_due(self) -> bool:
        interval = self.train_cfg.media_detail_every_n_steps
        return interval > 0 and self.global_step > 0 and self.global_step % interval == 0

    def _media_due(self) -> bool:
        interval = self.train_cfg.media_every_n_steps
        return (interval > 0 and self.global_step % interval == 0) or self._media_detail_due()

    def _flow_monitor_due(self) -> bool:
        cfg = getattr(self.train_cfg, "flow_monitor", None)
        return (cfg is not None and cfg.enabled and self.global_rank == 0
                and self.logger is not None and self._media_due())

    def _get_flow_monitor(self) -> FlowMonitor:
        """Built once; a plain attribute (FlowMonitor is not an nn.Module), so its SEA-RAFT never
        enters state_dict, checkpoints, DDP or the optimizer."""
        monitor = self.__dict__.get("_flow_monitor")
        if monitor is None:
            cfg = self.train_cfg.flow_monitor
            flow_cfg = next((l.cfg for l in getattr(self, "losses", []) if isinstance(l, LossOpticalFlow)), None)
            monitor = FlowMonitor(cfg.max_pairs, cfg.flow_range_px, flow_cfg)
            self.__dict__["_flow_monitor"] = monitor
        return monitor

    def _run_flow_monitor(self, images, num_cameras: int, chunks, encoder_out, stage: str, batch) -> None:
        """Monitoring only, on media steps (rank 0): RAFT vs motion-head flow panel and EPE scalars.
        Never affects training; any exception prints a warning and is swallowed."""
        if not self._flow_monitor_due():
            return
        try:
            with torch.no_grad():
                result = self._get_flow_monitor().run(images, num_cameras, chunks,
                                                      getattr(encoder_out, "optical_flow", None))
            if result is None:
                return
            caption = f"{', '.join(batch['scene'])} | global_step={self.global_step} | monitoring only"
            self.logger.log_image(f"media_{stage}/flow_compare", [prep_image(result.panel)],
                                  step=self.global_step, caption=[caption])
            prefix = "monitor/" if stage == "train" else f"monitor/{stage}_"
            self.logger.log_metrics({prefix + k: v for k, v in result.metrics.items()}, step=self.global_step)
        except Exception as error:  # monitoring must never stop training
            print(f"WARNING: flow monitor failed at step {self.global_step} ({stage}): "
                  f"{type(error).__name__}: {error}", flush=True)

    def _log_comparison_and_video(
        self,
        batch: BatchedExample,
        output: DecoderOutput,
        depth_dict: dict,
        distill_infos: DistillationOutput | None,
        log_key: str,
        visualization_cache: dict | None = None,
        key: str = "target",
        target_output: DecoderOutput | None = None,
        sample_index: int = 0,
        log_images: bool = True,
        log_videos: bool = True,
        log_context: bool | None = None,
    ) -> None:
        if log_context is None:
            log_context = log_images
        if self.global_rank != 0 or self.logger is None or not (log_images or log_videos or log_context):
            return
        stage = log_key.split("_")[-1]
        group = f"media_{stage}"
        if stage == "train" and getattr(self, "_last_train_media_step", None) == self.global_step:
            return
        detailed = self._media_detail_due()
        render_output = target_output if target_output is not None else output
        render_key = "target" if target_output is not None else key
        render_name = "target_rgb" if render_key == "target" else "context_rgb"
        scene = ", ".join(batch["scene"])
        caption = f"{scene} | global_step={self.global_step} | sample_index={sample_index}"
        if stage == "val" and key == "target" and target_output is None:
            caption += " | evaluation=target_reconstruction"
        if log_context:
            self.logger.log_image(
                f"{group}/context_overview",
                [prep_image(context_overview(batch, self.train_cfg.media_context_tile_size, self._chunks(batch)))],
                step=self.global_step, caption=[caption],
            )
        if log_images:
            # Normal/error maps and cached flow need no additional inference.
            panels = Visualizer.create_comparison_panels(
                batch=batch,
                output=output,
                depth_dict=depth_dict,
                distill_infos=distill_infos,
                visualization_cache=visualization_cache,
                key=key,
                frames_per_camera=self.train_cfg.media_frames_per_camera,
                detailed=True,
                include_rgb=key == "context",
            )
            if "rgb" in panels:
                panels["context_rgb"] = panels.pop("rgb")
            panels[render_name] = Visualizer.create_rgb_panel(
                batch, render_output, render_key, self.train_cfg.media_frames_per_camera,
            )
            alpha = coverage_panel(batch, render_output, render_key, self.train_cfg.media_frames_per_camera)
            if alpha is not None:
                panels["alpha"] = alpha
            cameras = int(batch["num_cameras"][0])
            for name, (images, captions) in panels.items():
                source = render_key if name in (render_name, "alpha") else key
                columns = min(self.train_cfg.media_frames_per_camera, batch[source]["image"].shape[1] // cameras)
                comparison = concat_gallery(images, captions, columns)
                self.logger.log_image(
                    f"{group}/{name}",
                    [prep_image(comparison)],
                    step=self.global_step,
                    caption=[f"{caption} | source={source}"],
                )
        if log_videos and self.train_cfg.media_target_video and isinstance(self.logger, WandbLogger):
            movie = target_video(batch, render_output, render_key, self.global_step, self._chunks(batch))
            if movie is not None:
                self.logger.log_metrics({
                    f"{group}/{render_key}_video": wandb.Video(
                        movie.cpu().numpy(), fps=6, format="mp4", caption=caption,
                    ),
                }, step=self.global_step)
        if stage == "train":
            self._last_train_media_step = self.global_step

    def _unit_views(self, num_views: int, num_cameras: int, chunks=None) -> list[int]:
        """Views that fix the teacher unit r1: the first (anchor) chunk."""
        return chunk_view_indices(num_views, num_cameras, self.train_cfg.num_chunks if chunks is None else chunks)[0]

    def _teacher_conditioning_enabled(self) -> bool:
        """Teacher-pose conditioning needs the teacher (distill loss) and per-chunk cameras."""
        encoder_cfg = getattr(self.model.encoder, "cfg", None)
        return (self.distill_manager is not None and self.train_cfg.pose_condition_prob > 0
                and not getattr(encoder_cfg, "fixed_anchor_pose", False))

    def _pose_inputs(self, distill_infos: DistillationOutput | None, num_cameras: int, conditioned: bool,
                     views: BatchedViews) -> dict:
        """Repeat the teacher rig from the common time with the lowest GT camera error.

        GT only selects a time; condition values remain actual teacher predictions.
        """
        if not conditioned:
            return {}
        assert distill_infos is not None, "pose conditioning needs the distillation teacher"
        c2w, intrinsics, selected = select_teacher_rig(
            distill_infos["extrinsic_c2w"], distill_infos["intrinsic"],
            views["extrinsics"], views["intrinsics"], views["temporal_frame"],
            num_cameras, tuple(views["image"].shape[-2:]))
        for key in ("frame", "score", "rotation_deg", "translation_rel", "intrinsics_rel"):
            self.log(f"info/pose_condition_{key}", selected[key].float().mean())
        return {"input_extrinsics": c2w, "input_intrinsics": intrinsics}

    def _teacher_pose_inputs(self, views: BatchedViews) -> dict:
        """The teacher is always conditioned on the dataset cameras (normalised intrinsics)."""
        if views.get("extrinsics") is None or views.get("intrinsics") is None:
            raise ValueError("the teacher needs dataset extrinsics and intrinsics")
        return {"extrinsics": views["extrinsics"], "intrinsics": views["intrinsics"]}
