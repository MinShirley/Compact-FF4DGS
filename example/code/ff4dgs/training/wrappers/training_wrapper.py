"""Training-specific functionality for model wrapper."""

import dataclasses
import gc

import torch
from jaxtyping import Float
from torch import Tensor

from ff4dgs.data.types import BatchedExample, BatchedViews
from ff4dgs.utils.step_tracker import StepTracker
from ff4dgs.model.encoder.types import EncoderOutput
from ff4dgs.training.distillation.types import DistillationOutput
from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.training.wrappers.base_wrapper import ModelWrapperBase
from ff4dgs.training.losses.computer import LossComputer
from ff4dgs.utils.chunks import chunk_first_view, render_by_chunk, target_chunk_ids, view_chunk_ids


class TrainingMixin(ModelWrapperBase):
    """Mixin providing training step and visualization logic."""

    loss_computer: LossComputer
    step_tracker: StepTracker | None

    def on_train_epoch_start(self) -> None:
        """Propagate epoch index to dataset and sampler for deterministic shuffling."""
        if hasattr(self.trainer.datamodule.train_loader.dataset, "set_epoch"):
            self.trainer.datamodule.train_loader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.datamodule.train_loader.batch_sampler, "set_epoch"):
            self.trainer.datamodule.train_loader.batch_sampler.set_epoch(self.current_epoch)

    def training_step(self, batch, batch_idx):
        """Run one training iteration: distillation, encoder, decoder, loss, logging."""
        num_cameras = int(batch["num_cameras"][0])
        context: BatchedViews = batch["context"]
        target: BatchedViews  = batch["target"]
        _, _, _, h, w = target["image"].shape
        chunks = self._chunks(batch)  # sizes [A, N, N+1] of this batch, or the chunk count

        # Distillation: the teacher sees the whole window at once; its outputs are in the unit r1
        # of the first (anchor) chunk.
        distill_infos = None
        if self.distill_manager is not None:
            distill_infos = self.distill_manager.run(
                image=context["image"],
                num_cameras=num_cameras,
                unit_views=self._unit_views(context["image"].shape[1], num_cameras, chunks),
                **self._teacher_pose_inputs(context),
            )

        # Teacher-pose conditioning on a random fraction of steps (legacy; needs the teacher and
        # is off with fixed_anchor_pose). Without it the student runs pose-free.
        conditioned = self._teacher_conditioning_enabled() and bool(torch.rand(()) < self.train_cfg.pose_condition_prob)
        batch["num_chunks"] = chunks  # read by the optical-flow loss (count or sizes)
        self.log("info/pose_conditioned", float(conditioned))

        # Encoder: Gaussians and camera poses from the context views, chunk after chunk.
        encoder_out: EncoderOutput = self.model.encoder(
            images=context["image"],
            num_cameras=num_cameras,
            **self._encoder_inputs(context, chunks),
            **self._pose_inputs(distill_infos, num_cameras, conditioned, context),
        )
        if getattr(encoder_out, "lifespan_stats", None):
            self._log_lifespan_stats(encoder_out)

        if getattr(self.train_cfg, "temporal_bank_gs_select", False):
            self.model.configure_intra_gs_selection(self.train_cfg, self.global_step)
            dense = encoder_out.gaussians
            dense_counts = encoder_out.gaussian_chunk_counts
            encoder_out = self.model.select_intra_gaussians(
                encoder_out, context["image"], context["timestamp"], num_cameras, chunks)
            if encoder_out.gaussians is not dense:  # pre-selection losses (loss.sparse_velocity.pre_selection)
                encoder_out = dataclasses.replace(encoder_out, dense_gaussians=dense)
        if getattr(encoder_out, "intra_gs_selection_stats", None) is not None:
            for k in range(len(encoder_out.gaussian_chunk_counts)):
                stats = [s for s in encoder_out.intra_gs_selection_stats if s["chunk"] == k]
                for key in ("candidates", "unique", "recovery_added", "selected"):
                    self.log(f"intra_gs/chunk{k}/{key}", sum(s[key] for s in stats) / len(stats))
                if "intra_selected" in stats[0]:
                    for key in ("intra_selected", "bank_before"):
                        self.log(f"temporal_bank/chunk{k}/{key}", sum(s[key] for s in stats) / len(stats))
                    intra = sum(s["intra_selected"] for s in stats)
                    # intra stage: kept / candidates; bank stage: kept after the bank / intra-kept
                    self.log(f"temporal_bank/chunk{k}/intra_keep_ratio", intra / sum(s["candidates"] for s in stats))
                    self.log(f"temporal_bank/chunk{k}/bank_keep_ratio",
                             sum(s["selected"] for s in stats) / max(intra, 1))
                    # flagged pixels over all selection renders of the chunk: share added by each extra rule
                    extra = {name: stats[0].get(f"flag_{name}_only", 0) for name in ("depth", "structure")}
                    total = stats[0].get("flag_rgb", 0) + sum(extra.values())
                    if total:
                        for name, value in extra.items():
                            if value:
                                self.log(f"temporal_bank/chunk{k}/flag_{name}_only_frac", value / total)
                self.log(f"intra_gs/chunk{k}/keep_ratio",
                         sum(s["selected"] for s in stats) / sum(s["candidates"] for s in stats))

        # Assign each view to its chunk for rendering and target camera lookup.
        view_chunks = self._view_chunks(context, target, num_cameras, chunks)
        target_extrinsics, target_intrinsics = self._get_target_poses(
            context, target, encoder_out, num_cameras, view_chunks[1], chunks)
        target_for_render = {**target, "extrinsics": target_extrinsics, "intrinsics": target_intrinsics}

        # Decoder: render context and target views in a single batched pass.
        output_context, output_target = self._render_all_views(
            encoder_out, context, target_for_render, (h, w), view_chunks)

        # Loss computation
        total_loss, visualization_cache = self.loss_computer.compute_total_loss(
            output_context=output_context,
            output_target=output_target,
            batch=batch,
            gaussians=encoder_out.gaussians,
            depth_dict=encoder_out.depth,
            distill_infos=distill_infos,
            encoder_output_context=encoder_out,
            logger_fn=self.log,
            global_step=self.global_step,
            collect_visualizations=self.global_rank == 0 and self._media_due(),
        )

        dense_weight = float(getattr(self.train_cfg, "dense_render_weight", 0.0))
        if dense_weight > 0 and getattr(encoder_out, "dense_gaussians", None) is not None:
            total_loss = total_loss + dense_weight * self._dense_render_loss(
                encoder_out, dense_counts, context, target_for_render, (h, w), view_chunks, batch)
            self.log("loss/total_with_dense", total_loss)

        with torch.no_grad():
            self._log_and_visualize(
                batch=batch,
                output_context=output_context,
                output_target=output_target,
                encoder_out=encoder_out,
                distill_infos=distill_infos,
                total_loss=total_loss,
                visualization_cache=visualization_cache,
                pose_conditioned=conditioned,
            )

        if self._media_due():  # monitoring only: RAFT vs motion-head flow, never a loss input
            self._run_flow_monitor(context["image"], num_cameras, chunks, encoder_out, "train", batch)
            self._log_selection_motion(context["image"], num_cameras, chunks, encoder_out, batch)

        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        if self.global_step % 50 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        return total_loss

    DENSE_RENDER_LOSSES = ("mse", "lpips", "ssim")

    def _log_lifespan_stats(self, encoder_out: EncoderOutput) -> None:
        """Detached pre-selection motion-pixel / GS ratios, one set per encoded chunk."""
        for k, stats in enumerate(getattr(encoder_out, "lifespan_stats", None) or []):
            for key, value in stats.items():
                self.log(f"lifespan/chunk{k}/{key}", value)

    def _dense_render_loss(self, encoder_out, dense_counts, context, target, image_shape, view_chunks, batch):
        """Photometric losses for the configured render of all pre-selection candidates."""
        dense = dataclasses.replace(encoder_out, gaussians=encoder_out.dense_gaussians,
                                    gaussian_chunk_counts=dense_counts)
        out_ctx, out_tgt = self._render_all_views(
            dense, context, target, image_shape, view_chunks, cumulative=self.train_cfg.dense_render_cumulative
        )
        total = out_tgt.color.sum() * 0.0
        with torch.autocast("cuda", enabled=False):
            for loss_fn in self.loss_computer.losses:
                if getattr(loss_fn, "name", None) in self.DENSE_RENDER_LOSSES:
                    loss = loss_fn(out_ctx, out_tgt, batch, dense.gaussians, encoder_out.depth, self.global_step,
                                   warmup_steps=self.train_cfg.warmup_steps_regularization,
                                   encoder_output_context=dense)
                    self.log(f"loss_dense/{loss_fn.name}", loss)
                    total = total + loss
        return total

    def _log_selection_motion(self, images, num_cameras, chunks, encoder_out, batch) -> None:
        """Monitoring only (media steps, rank 0): pre-selection motion maps and keep masks."""
        if (self.global_rank != 0 or self.logger is None
                or getattr(encoder_out, "dense_gaussians", None) is None):
            return
        try:
            from ff4dgs.training.logger.visualization.selection_panel import selection_motion_panel
            from ff4dgs.utils.image import prep_image
            num_chunks = self.train_cfg.num_chunks if chunks is None else chunks
            panel, scalars = selection_motion_panel(
                images[0], encoder_out.dense_gaussians, encoder_out.gs_selection_masks, num_cameras,
                num_chunks, self.model.encoder.gaussian_head.stride)
            caption = f"{', '.join(batch['scene'])} | global_step={self.global_step} | pre-selection"
            self.logger.log_image("media_train/selection_motion", [prep_image(panel)],
                                  step=self.global_step, caption=[caption])
            self.logger.log_metrics({f"monitor/selection/{k}": v for k, v in scalars.items()},
                                    step=self.global_step)
        except Exception as error:  # monitoring must never stop training
            print(f"WARNING: selection motion panel failed at step {self.global_step}: "
                  f"{type(error).__name__}: {error}", flush=True)

    def _view_chunks(
        self,
        context: BatchedViews,
        target: BatchedViews,
        num_cameras: int,
        chunks=None,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Chunk of every context and target view ([B, V] each), or (None, None) for a single chunk.
        Context views follow ff4dgs.utils.chunks; a target belongs to the chunk of its camera whose
        span it falls in (see target_chunk_ids)."""
        num_chunks = self.train_cfg.num_chunks if chunks is None else chunks
        if (num_chunks if isinstance(num_chunks, int) else len(num_chunks)) <= 1:
            return None, None
        b, v_ctx = context["image"].shape[:2]
        device = context["image"].device
        ctx_chunk = torch.tensor(view_chunk_ids(v_ctx, num_cameras, num_chunks), device=device)
        tgt_chunk = target_chunk_ids(context.get("timestamp"), target.get("timestamp"), num_cameras, num_chunks)
        return ctx_chunk[None].expand(b, -1), tgt_chunk.to(device)

    def _get_target_poses(
        self,
        context: BatchedViews,
        target: BatchedViews,
        encoder_out: EncoderOutput,
        num_cameras: int,
        target_chunk: Tensor | None = None,
        chunks=None,
    ) -> tuple[
        Float[Tensor, "batch v_target 4 4"],  # extrinsics c2w
        Float[Tensor, "batch v_target 3 3"],  # intrinsics
    ]:
        """Target views come from the context cameras (static rig, camera-major). Each target takes
        the pose and intrinsics of its camera's first context frame in the target's own chunk
        (`target_chunk` [B, V_target]); without chunks, its camera's first context frame. With
        fixed_anchor_pose every chunk holds the anchor rig. Not detached: losses reach the poses."""
        ctx_extr   = encoder_out.camera_pose["extrinsic_c2w"]
        ctx_intr   = encoder_out.camera_pose["intrinsic"]
        b, v_target = target["image"].shape[:2]
        v_context  = ctx_extr.shape[1]
        ctx_per_cam, tgt_per_cam = v_context // num_cameras, v_target // num_cameras
        assert ctx_per_cam * num_cameras == v_context and tgt_per_cam * num_cameras == v_target
        if target_chunk is None:
            return (
                ctx_extr[:, ::ctx_per_cam].repeat_interleave(tgt_per_cam, dim=1),
                ctx_intr[:, ::ctx_per_cam].repeat_interleave(tgt_per_cam, dim=1),
            )
        num_chunks = self.train_cfg.num_chunks if chunks is None else chunks
        src = chunk_first_view(target_chunk, num_cameras, v_context, num_chunks)       # [B, V_target]
        rows = torch.arange(b, device=src.device)[:, None]
        return ctx_extr[rows, src], ctx_intr[rows, src]

    def _render_all_views(
        self,
        encoder_out: EncoderOutput,
        context: BatchedViews,
        target: BatchedViews,
        image_shape: tuple[int, int],
        view_chunks: tuple[Tensor | None, Tensor | None] = (None, None),
        *,
        cumulative: bool | None = None,
    ) -> tuple[DecoderOutput, DecoderOutput]:
        """Render context and target together, using the temporal bank policy unless overridden."""
        if cumulative is None:
            cumulative = bool(getattr(getattr(self, "train_cfg", None), "temporal_bank_gs_select", False))
        ctx_extr = encoder_out.camera_pose["extrinsic_c2w"]
        ctx_intr = encoder_out.camera_pose["intrinsic"]
        ctx_ts, tgt_ts = context.get("timestamp"), target.get("timestamp")
        ctx_chunk, tgt_chunk = view_chunks
        view_chunk = None if ctx_chunk is None else torch.cat([ctx_chunk, tgt_chunk], dim=1)

        # Concatenate context and target along the view dimension for a single forward pass.
        out = render_by_chunk(
            self.model.decoder.forward,
            encoder_out.gaussians,
            encoder_out.gaussian_chunk_counts if view_chunk is not None else None,
            view_chunk,
            extrinsics=torch.cat([ctx_extr, target["extrinsics"]], dim=1),
            intrinsics=torch.cat([ctx_intr, target["intrinsics"]], dim=1),
            image_shape=image_shape,
            ts=torch.cat([ctx_ts, tgt_ts], dim=1) if ctx_ts is not None and tgt_ts is not None else None,
            cumulative=cumulative,
        )

        # Split the joint output back into context and target views.
        v = ctx_extr.shape[1]
        output_context = DecoderOutput(
            color=out.color[:, :v],
            depth=out.depth[:, :v] if out.depth is not None else None,
            alpha=out.alpha[:, :v] if out.alpha is not None else None,
        )
        output_target = DecoderOutput(
            color=out.color[:, v:],
            depth=out.depth[:, v:] if out.depth is not None else None,
            alpha=out.alpha[:, v:] if out.alpha is not None else None,
        )
        return output_context, output_target

    def _log_and_visualize(
        self,
        batch: BatchedExample,
        output_context: DecoderOutput,
        output_target: DecoderOutput,
        encoder_out: EncoderOutput,
        distill_infos: DistillationOutput | None,
        total_loss: Float[Tensor, ""],
        visualization_cache: dict | None = None,
        pose_conditioned: bool = False,
    ) -> None:
        """Log metrics and, at validation frequency, a comparison image and rendered video."""
        split_psnr = {}
        tag = "cond" if pose_conditioned else "free"

        def log_metric(name, value):
            self.log(name, value)
            if name in ("train/psnr_probabilistic", "train/psnr_target"):
                split_psnr[f"{name}_{tag}"] = value

        self.log("info/global_step", self.global_step)
        self.metrics_logger.log_training_metrics(
            output=output_context,
            target_output=output_target,
            batch=batch,
            gaussians=encoder_out.gaussians,
            depth_dict=encoder_out.depth,
            distill_infos=distill_infos,
            logger_fn=log_metric,
        )

        if self.global_rank == 0 and self.global_step % self.train_cfg.print_log_every_n_steps == 0:
            # Emit only this batch's mode. Conditional self.log keys retain their previous
            # on-step value in Lightning, which would repeat stale PSNR under the other mode.
            # Like existing train metrics, these are rank-zero batch snapshots; no collective.
            metrics = {name: float(value) for name, value in split_psnr.items()}
            for logger in self.trainer.loggers:
                logger.log_metrics(metrics, step=self.global_step)
            print(f"train step {self.global_step}; scene = {batch['scene'][0]}; loss = {total_loss:.6f}")

        if self._media_due():
            self._log_comparison_and_video(
                batch=batch,
                output=output_context,
                depth_dict=encoder_out.depth,
                distill_infos=distill_infos,
                log_key="comparison_train",
                visualization_cache=visualization_cache,
                key="context",
                target_output=output_target,
            )

    def on_after_backward(self) -> None:
        """Log per-parameter RMS gradient norm."""
        tower = getattr(self.model.encoder.gaussian_head, "appearance_tower", None)
        if tower is not None:
            tower_grads = [p.grad.detach().float().square().sum() for p in tower.parameters() if p.grad is not None]
            if not tower_grads:
                raise RuntimeError("FineSplat tower is connected but received no gradients")
            tower_norm = torch.stack(tower_grads).sum().sqrt()
            if not torch.isfinite(tower_norm):
                raise RuntimeError("FineSplat tower gradient is non-finite")
            self.log("loss/appearance_grad_norm", tower_norm)
            if self.global_step < 3:
                print(f"FineSplat backward step {self.global_step}: grad_norm={tower_norm.item():.6g}", flush=True)
        grad_norms = [
            p.grad.detach().norm(2) for p in self.parameters() if p.grad is not None
        ]
        if grad_norms:
            # Keep the original RMS of per-parameter norms, including Python-float precision
            # for the reduction, without a device-to-host synchronization per parameter.
            grad_rms = torch.stack(grad_norms).to(torch.float64).square().mean().sqrt()
            self.log("loss/grad_norm", grad_rms)
