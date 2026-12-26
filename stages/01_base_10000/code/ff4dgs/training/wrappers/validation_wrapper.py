"""Validation-specific functionality for model wrapper."""

import math
import random
from functools import partial

import torch

from ff4dgs.training.wrappers.base_wrapper import ModelWrapperBase
from ff4dgs.utils.chunks import render_by_chunk, view_chunk_ids


class ValidationMixin(ModelWrapperBase):
    """Mixin providing validation step logic."""

    def on_validation_epoch_start(self) -> None:
        print(f"Validation epoch start on rank {self.trainer.global_rank}")
        self._select_validation_video()
        # Propagate epoch index so the validation dataset/sampler can shuffle deterministically.
        if hasattr(self.trainer.datamodule.val_loader.dataset, "set_epoch"):
            self.trainer.datamodule.val_loader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.datamodule.val_loader.batch_sampler, "set_epoch"):
            self.trainer.datamodule.val_loader.batch_sampler.set_epoch(self.current_epoch)

    def _select_validation_video(self) -> None:
        """Pick one batch for context and video without consuming training RNG."""
        self._val_video_batch_idx = None
        self._val_video_logged = False
        self._val_context_logged = False
        if not self._media_due():
            return
        counts = (
            self.trainer.num_sanity_val_batches
            if self.trainer.sanity_checking
            else self.trainer.num_val_batches
        )
        count = counts[0] if counts else 0
        count = int(count) if math.isfinite(count) else self.train_cfg.media_max_val_batches
        if count > 0:
            if not hasattr(self, "_val_video_rng"):
                self._val_video_rng = random.Random()
            self._val_video_batch_idx = self._val_video_rng.randrange(count)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1, "validation expects batch size 1"
        num_cameras = int(batch.get("num_cameras", [1])[0])
        target_image = batch["target"]["image"]
        timestamps = batch["target"].get("timestamp")
        target_extrinsics = batch["target"].get("extrinsics")
        target_intrinsics = batch["target"].get("intrinsics")

        # Run teacher model to get pseudo-GT depth for visualization.
        distill_infos = None
        if self.distill_manager is not None:
            distill_infos = self.distill_manager.run(
                target_image,
                num_cameras=num_cameras,
                unit_views=self._unit_views(target_image.shape[1], num_cameras),
                **self._teacher_pose_inputs(batch["target"]),
            )

        # Lightning otherwise uses its pre-validation batch counter here, which
        # can lag the optimizer step used by the validation images by one.
        self.log("step", float(self.global_step))
        val_log = partial(self.log, sync_dist=True, batch_size=b)
        val_log("val/GS_num", h * w * v)

        # With teacher-pose conditioning (legacy) every validation batch runs in both modes (the
        # split is too small to alternate): `<metric>_cond` and `<metric>_free`, and `<metric>` is
        # their mean. Without it (no teacher, or fixed_anchor_pose) there is one pose-free pass.
        both = self._teacher_conditioning_enabled()
        modes = [("cond", True), ("free", False)] if both else [("", False)]
        totals: dict[str, list] = {}
        encoder_output = output = None
        if getattr(self.train_cfg, "temporal_bank_gs_select", False):
            self.model.configure_intra_gs_selection(self.train_cfg, self.global_step)
        # Targets come in equal chunks; with a variable chunk count the batch's layout decides it.
        sizes = batch.get("chunk_sizes")
        val_chunks = len(sizes[0]) if sizes else int(self.train_cfg.num_chunks)
        for tag, conditioned in modes:
            # Predict Gaussians and camera poses from the target views.
            mode_encoder_output = self.model(
                target_image,
                num_cameras=num_cameras,
                **self._encoder_inputs(batch["target"], chunks=val_chunks),
                **self._pose_inputs(distill_infos, num_cameras, conditioned, batch["target"]),
            )

            # Render the input views from the predicted Gaussians, each view only with its own
            # chunk's Gaussians (as in training).
            num_chunks = val_chunks
            view_chunk = None
            if num_chunks > 1:
                view_chunk = torch.tensor(view_chunk_ids(v, num_cameras, num_chunks), device=target_image.device)[None]
            mode_output = render_by_chunk(
                lambda ts=None, **kw: self.model.render(timestamps=ts, **kw),
                mode_encoder_output.gaussians,
                mode_encoder_output.gaussian_chunk_counts,
                view_chunk,
                extrinsics=mode_encoder_output.camera_pose["extrinsic_c2w"],
                intrinsics=mode_encoder_output.camera_pose["intrinsic"],
                image_shape=(h, w),
                ts=timestamps,
                cumulative=bool(getattr(self.train_cfg, "temporal_bank_gs_select", False)),
            )

            def log_mode(name, value, tag=tag):
                if tag:
                    val_log(f"{name}_{tag}", value)
                totals.setdefault(name, []).append(torch.as_tensor(value, dtype=torch.float32, device=self.device))

            # Log image quality and depth metrics.
            self.metrics_logger.log_validation_metrics(
                rgb_gt=target_image[0].float(),
                rgb_pred=mode_output.color[0].float(),
                output=mode_output,
                depth_dict=mode_encoder_output.depth,
                distill_infos=distill_infos,
                logger_fn=log_mode,
            )
            camera_loss = self._camera_loss()
            if camera_loss is not None:  # same GT camera terms, no gradient (validation)
                terms = camera_loss.terms(mode_encoder_output, batch["target"], num_cameras, val_chunks)
                for key, value in terms.items():
                    group, name = key.split("/", 1)
                    log_mode(f"val/loss_{name}" if group == "loss" else f"monitor/val_{name}", value.detach())
            if encoder_output is None:  # media show the first (conditioned) pass
                encoder_output, output = mode_encoder_output, mode_output
        for name, values in totals.items():
            val_log(name, torch.stack(values).mean())

        if batch_idx == 0 and self._media_due():  # monitoring only, first val batch
            self._run_flow_monitor(target_image, num_cameras, val_chunks,
                                   encoder_output, "val", batch)

        # Context and video share one random sample, even outside the budget
        # used for other image summaries.
        log_images = batch_idx < self.train_cfg.media_max_val_batches
        log_videos = batch_idx == self._val_video_batch_idx and not self._val_video_logged
        log_context = batch_idx == self._val_video_batch_idx and not self._val_context_logged
        if self.global_rank == 0 and self._media_due() and (log_images or log_videos or log_context):
            self._log_comparison_and_video(
                batch=batch,
                output=output,
                depth_dict=encoder_output.depth,
                distill_infos=distill_infos,
                log_key="comparison_val",
                key="target",
                sample_index=batch_idx,
                log_images=log_images,
                log_videos=log_videos,
                log_context=log_context,
            )
            if log_videos:
                self._val_video_logged = True
            if log_context:
                self._val_context_logged = True
