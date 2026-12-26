"""Optical Flow Consistency Loss for 4D Gaussian velocity supervision."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from dotdict import dotdict
from jaxtyping import Bool, Float
from torch import Tensor
from torchvision.utils import flow_to_image

from ff4dgs.data.types import BatchedExample
from ff4dgs.paths import resolve_pretrained
from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.model.encoder.types import EncoderOutput
from ff4dgs.model.types import Gaussians
from ff4dgs.training.losses.base import Loss
from ff4dgs.utils.chunks import view_chunk_ids


SUBPIXEL_NOISE = 1.0   # RAFT flow magnitude below this (px) is treated as noise


def build_sea_raft(pretrained: str, device: torch.device) -> torch.nn.Module:
    """SEA-RAFT (vendored) with the given local weights, frozen, in eval mode on *device*."""
    from ff4dgs.vendor.sea_raft.raft import RAFT
    args = dotdict(dict(
        dim=128, radius=4, iters=12, block_dims=[64, 128, 256],
        initial_dim=64, num_blocks=2, pretrain="resnet34",
        use_var=True, var_min=0, var_max=10,
    ))
    net = RAFT.from_pretrained(resolve_pretrained(pretrained), args=args)
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def sea_raft_flow(
    net: torch.nn.Module,
    img1: Float[Tensor, "B 3 H W"],
    img2: Float[Tensor, "B 3 H W"],
) -> Float[Tensor, "B 2 H W"]:
    """SEA-RAFT flow img1 -> img2 for images in [0, 1] (padded to a multiple of 8, cropped back)."""
    img1, img2 = img1 * 255.0, img2 * 255.0
    B, _, H, W = img1.shape
    pad_h, pad_w = (8 - H % 8) % 8, (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        img1 = F.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
        img2 = F.pad(img2, (0, pad_w, 0, pad_h), mode="replicate")
    # Inference mode: the frozen teacher's flow is all that is used; test_mode=False would
    # also build the per-iteration mixture-likelihood maps of SEA-RAFT's training loss.
    flow = net(img1, img2, test_mode=True)["flow"][-1]
    return flow[:, :, :H, :W]


def zero_subpixel_flow(flow: Float[Tensor, "P H W 2"]) -> Float[Tensor, "P H W 2"]:
    """Zero sub-pixel RAFT noise in place so it does not dilute the moving-pixel mask."""
    flow[flow.norm(dim=-1) < SUBPIXEL_NOISE] = 0.0
    return flow


def warp_flow(
    flow: Float[Tensor, "H W 2"],
    displacement: Float[Tensor, "H W 2"],
) -> Float[Tensor, "H W 2"]:
    """Warp *flow* by *displacement* using bilinear sampling."""
    H, W = flow.shape[:2]
    gy, gx = torch.meshgrid(
        torch.arange(H, device=flow.device, dtype=torch.float32),
        torch.arange(W, device=flow.device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack([
        2.0 * (gx + displacement[..., 0]) / (W - 1) - 1.0,
        2.0 * (gy + displacement[..., 1]) / (H - 1) - 1.0,
    ], dim=-1).unsqueeze(0)
    warped = F.grid_sample(
        flow.permute(2, 0, 1).unsqueeze(0), grid,
        mode="bilinear", padding_mode="border", align_corners=True,
    )
    return warped.squeeze(0).permute(1, 2, 0)


def occlusion_visible(
    target_flow: Float[Tensor, "H W 2"],
    reverse_flow: Float[Tensor, "H W 2"],
    threshold: float,
) -> Bool[Tensor, "H W"]:
    """Forward-backward cycle check: True where the cycle error is at most *threshold* px."""
    cycle_err = (target_flow + warp_flow(reverse_flow, target_flow)).norm(dim=-1)
    return cycle_err <= threshold


def motion_head_flow(flow_fwd: Tensor, flow_bwd: Tensor, b: int, v1: int, v2: int) -> Float[Tensor, "H W 2"]:
    """The motion head's image-plane displacement of view v1 towards v2 ([B, V, 2, H, W] inputs);
    the quantity the flow term supervises."""
    return (flow_fwd[b, v1] if v1 < v2 else flow_bwd[b, v1]).permute(1, 2, 0)


@dataclass
class LossOpticalFlowCfg:
    weight: float = 1.0

    flow_threshold: float = 2.0    # Ignore flow vectors smaller than this (pixels)
    max_flow: float = 150.0        # Clamp extreme flow magnitudes
    max_pairs: int = 0             # 0 = use all pairs
    warmup_steps: int = 0

    motion_weight: float = 20.0    # Extra weight for moving pixels
    only_moving_pixels: bool = True
    smooth_l1_beta: float = 1.0

    occlusion_aware: bool = True
    occlusion_threshold: float = 30.0  # Cycle error (px) above which pixel is occluded

    # Static term: where SEA-RAFT flow < static_threshold px (and visible), pull the motion-head
    # flow to zero (mean L1 norm, px), weighted by static_weight independently of `weight`.
    static_weight: float = 0.0
    # Static depth term: on the same RAFT-static pixels, pull the head's relative depth change
    # |dZ / Z| to zero (camera-axis motion is invisible to 2D flow); weighted independently.
    static_dz_weight: float = 0.0
    static_threshold: float = 1.0


    raft_pretrained: str = "MemorySlices/Tartan-C-T-TSKH-spring540x960-M"
    raft_batch_pairs: int = 16  # SEA-RAFT pairs per forward call (cuDNN grid_sample size limit)


@dataclass
class LossOpticalFlowCfgWrapper:
    optical_flow: LossOpticalFlowCfg


class LossOpticalFlow(Loss[LossOpticalFlowCfg, LossOpticalFlowCfgWrapper]):
    """Supervises 3D velocity to produce 2D motion matching RAFT optical flow."""

    def __init__(self, cfg: LossOpticalFlowCfgWrapper) -> None:
        super().__init__(cfg)
        self.flow_net = None
        self._flow_net_device = None

    def _ensure_flow_net(self, device: torch.device) -> None:
        """Lazily load SEA-RAFT onto *device* (no-op if already loaded)."""
        if self.flow_net is not None:
            # A full-state resume may materialize the frozen teacher on CPU
            # before Lightning moves the wrapper. Keep its restored state.
            if self._flow_net_device != device:
                self.flow_net.to(device)
                self._flow_net_device = device
            self.flow_net.eval()
            return
        self.flow_net = build_sea_raft(self.cfg.raft_pretrained, device)
        self._flow_net_device = device

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Training checkpoints contain the lazily registered frozen teacher.
        # Recreate its module tree before PyTorch's strict recursive restore.
        if self.flow_net is None and any(k.startswith(prefix + "flow_net.") for k in state_dict):
            self._ensure_flow_net(torch.device("cpu"))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _collect_pairs(self, B: int, V: int, views_per_cam: int, num_chunks=1) -> list[tuple[int, int, int]]:
        """Return all consecutive same-camera (b, v1, v2) pairs in both directions.

        Only consecutive views that belong to the same camera are paired — this avoids
        comparing views from different cameras which share no overlapping scene content.
        Both (v, v+1) and (v+1, v) are included so the loop supervises fwd and bwd flow.
        """
        chunk_of = view_chunk_ids(views_per_cam, 1, num_chunks)  # chunk of each frame of a camera
        pairs = []
        for b in range(B):
            for v in range(V - 1):
                # same camera, and the same time chunk (chunks are encoded separately, so the
                # motion encoder has no pair across a chunk boundary)
                if v // views_per_cam == (v + 1) // views_per_cam and \
                        chunk_of[v % views_per_cam] == chunk_of[(v + 1) % views_per_cam]:
                    pairs += [(b, v, v + 1), (b, v + 1, v)]
        return pairs

    @torch.no_grad()
    def _compute_gt_flow(
        self,
        imgs: Float[Tensor, "B V 3 H W"],
        pairs: list[tuple[int, int, int]],
    ) -> Float[Tensor, "P H W 2"]:
        """Run SEA-RAFT on all pairs and return pseudo-GT optical flow.

        Sub-pixel noise (flow magnitude < 1 px) is zeroed out so it does not
        dilute the moving-pixel mask.
        """
        # SEA-RAFT runs in batches of pairs: one call over every pair (4+ chunks, 4 cameras) exceeds
        # the cuDNN grid_sample size limit (CUDNN_STATUS_NOT_SUPPORTED). Per-pair results are identical.
        step = max(1, self.cfg.raft_batch_pairs)
        flow = torch.cat([
            self.compute_optical_flow(
                torch.stack([imgs[b, v1] for b, v1, v2 in pairs[i:i + step]]),
                torch.stack([imgs[b, v2] for b, v1, v2 in pairs[i:i + step]]),
            )
            for i in range(0, len(pairs), step)
        ]).permute(0, 2, 3, 1)  # [P, H, W, 2]
        return zero_subpixel_flow(flow)

    def _subsample_pairs(
        self,
        pairs: list[tuple[int, int, int]],
        flow_gt: Float[Tensor, "P H W 2"],
    ) -> tuple[list[tuple[int, int, int]], Float[Tensor, "Q H W 2"]]:
        """Subsample pairs proportionally to average motion magnitude.

        Pairs with more motion are more likely to be selected, focusing the
        training budget on frames where velocities are actually visible.
        """
        scores = flow_gt.norm(dim=-1).mean(dim=(-1, -2))
        selected = torch.multinomial(
            scores if scores.sum() > 0 else torch.ones_like(scores),
            self.cfg.max_pairs, replacement=False,
        ).sort().values.tolist()
        return [pairs[i] for i in selected], flow_gt[selected]

    def _build_occlusion_mask(
        self,
        target_flow: Float[Tensor, "H W 2"],
        flow_gt: Float[Tensor, "P H W 2"],
        pair_to_idx: dict[tuple[int, int, int], int],
        b: int, v1: int, v2: int,
    ) -> Bool[Tensor, "H W"] | None:
        """Compute forward-backward cycle-consistency occlusion mask.

        Returns a boolean mask (True = visible) or None if the reverse pair
        is not available. A pixel is marked occluded when the cycle error —
        forward flow warped back by the backward flow — exceeds the threshold.
        """
        rev_i = pair_to_idx.get((b, v2, v1))
        if rev_i is None:
            return None
        return occlusion_visible(target_flow, flow_gt[rev_i], self.cfg.occlusion_threshold)

    def _write_vis_cache(
        self,
        visualization_cache: dict,
        vis_bufs: dict[str, list[Tensor]],
        valid_pairs: int,
    ) -> None:
        """Flush per-view flow visualizations into *visualization_cache*."""
        if valid_pairs == 0:
            return
        for k, suffix in (
            ("gt_fwd",   "gt_vis_fwd"),
            ("pred_fwd", "pred_vis_fwd"),
            ("gt_bwd",   "gt_vis_bwd"),
            ("pred_bwd", "pred_vis_bwd"),
        ):
            visualization_cache[f"optical_flow_{suffix}"] = torch.stack(vis_bufs[k])

    @torch.no_grad()
    def compute_optical_flow(
        self,
        img1: Float[Tensor, "B 3 H W"],
        img2: Float[Tensor, "B 3 H W"],
    ) -> Float[Tensor, "B 2 H W"]:
        """Compute SEA-RAFT optical flow between a batch of image pairs."""
        self._ensure_flow_net(img1.device)
        return sea_raft_flow(self.flow_net, img1, img2)

    def _compute_pixel_loss(
        self, pred: Tensor, target: Tensor, mask: Bool[Tensor, "H W"],
    ) -> Tensor:
        """Smooth-L1 flow loss with motion-weighted masking."""
        pixel_loss = F.smooth_l1_loss(pred, target, reduction="none", beta=self.cfg.smooth_l1_beta).sum(-1)

        if self.cfg.only_moving_pixels:
            # Average loss only over pixels with significant motion.
            moving = pixel_loss[mask]
            return moving.mean() if moving.numel() > 0 else pixel_loss.sum() * 0.0
        else:
            # Upweight moving pixels but still average over all pixels.
            weights = torch.ones_like(pixel_loss)
            weights[mask] = self.cfg.motion_weight
            return (weights * pixel_loss).mean()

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

        zero = gaussians.means.sum() * 0.0  # differentiable zero on the right device
        if global_step < self.cfg.warmup_steps:
            return zero
        if not (gaussians.is_4d() and gaussians.ms3_fwd is not None):
            return zero

        if self.cfg.weight == 0.0 and self.cfg.static_weight == 0.0 and self.cfg.static_dz_weight == 0.0:
            return zero  # flow terms off: SEA-RAFT is not run

        imgs       = batch["context"]["image"]   # [B, V, 3, H, W]
        timestamps = batch["context"].get("timestamp")
        B, V, _, H, W = imgs.shape
        if V < 2 or timestamps is None:
            return zero

        # Build pairs, compute pseudo-GT flow, optionally subsample.
        views_per_cam = V // int(batch["num_cameras"][0])
        pairs = self._collect_pairs(B, V, views_per_cam, batch.get("num_chunks", 1))
        if not pairs:
            return zero

        flow_gt = self._compute_gt_flow(imgs, pairs)

        # Reverse-pair lookup for forward-backward occlusion masking, over ALL pairs: the
        # subsampling below must not drop the reverse flow of a selected pair.
        all_flow_gt = flow_gt
        pair_to_idx = {(b, v1, v2): j for j, (b, v1, v2) in enumerate(pairs)}

        if self.cfg.max_pairs > 0 and len(pairs) > self.cfg.max_pairs:
            pairs, flow_gt = self._subsample_pairs(pairs, flow_gt)

        # The motion head's image-plane displacements (du, dv) are supervised directly.
        if encoder_output_context is None or encoder_output_context.optical_flow is None:
            raise RuntimeError("the optical-flow loss needs the motion encoder's flow")
        flow_fwd = encoder_output_context.optical_flow["motion_flow_fwd"]
        flow_bwd = encoder_output_context.optical_flow["motion_flow_bwd"]

        # Per-pair loss accumulation.
        total_loss, valid_pairs = zero, 0
        static_loss, static_pairs = zero, 0
        static_dz_loss, static_dz_pairs = zero, 0
        dz_fwd = encoder_output_context.optical_flow.get("motion_dz_fwd")
        dz_bwd = encoder_output_context.optical_flow.get("motion_dz_bwd")
        if self.cfg.static_dz_weight > 0.0 and (dz_fwd is None or dz_bwd is None):
            raise RuntimeError("static_dz_weight needs the motion encoder's relative depth change")
        do_vis = visualization_cache is not None
        vis_bufs = {k: [torch.zeros(3, H, W, device=imgs.device) for _ in range(V)]
                    for k in ("gt_fwd", "pred_fwd", "gt_bwd", "pred_bwd")} if do_vis else None

        for i, (b, v1, v2) in enumerate(pairs):
            target_flow = flow_gt[i].clamp(-self.cfg.max_flow, self.cfg.max_flow)
            magnitude   = target_flow.norm(dim=-1)
            mask        = magnitude > self.cfg.flow_threshold
            visible     = None

            if self.cfg.occlusion_aware:
                visible = self._build_occlusion_mask(target_flow, all_flow_gt, pair_to_idx, b, v1, v2)
                if visible is not None:
                    mask = mask & visible

            pred_flow = motion_head_flow(flow_fwd, flow_bwd, b, v1, v2)

            if self.cfg.static_weight > 0.0 or self.cfg.static_dz_weight > 0.0:
                static = magnitude < self.cfg.static_threshold
                if visible is not None:
                    static = static & visible
                if static.any():
                    if self.cfg.static_weight > 0.0:
                        static_loss = static_loss + pred_flow[static].norm(dim=-1).mean()
                        static_pairs += 1
                    if self.cfg.static_dz_weight > 0.0:
                        dz = dz_fwd[b, v1] if v1 < v2 else dz_bwd[b, v1]
                        static_dz_loss = static_dz_loss + dz[static].abs().mean()
                        static_dz_pairs += 1

            if self.cfg.weight == 0.0 or (self.cfg.only_moving_pixels and not mask.any()):
                continue

            # Out of place: total_loss starts as `zero`, which is also returned when no pair is valid.
            total_loss = total_loss + self._compute_pixel_loss(pred_flow, target_flow, mask)
            valid_pairs += 1

            if do_vis:
                gt_img   = flow_to_image(target_flow.permute(2, 0, 1)).float() / 255.0
                pred_img = flow_to_image(pred_flow.permute(2, 0, 1)).float() / 255.0
                (vis_bufs["gt_fwd"]   if v1 < v2 else vis_bufs["gt_bwd"]  )[v1] = gt_img
                (vis_bufs["pred_fwd"] if v1 < v2 else vis_bufs["pred_bwd"])[v1] = pred_img

        if do_vis:
            self._write_vis_cache(visualization_cache, vis_bufs, valid_pairs)

        loss = zero
        if valid_pairs > 0:
            loss = loss + self.cfg.weight * (total_loss / valid_pairs)
        if static_pairs > 0:
            loss = loss + self.cfg.static_weight * (static_loss / static_pairs)
        if static_dz_pairs > 0:
            loss = loss + self.cfg.static_dz_weight * (static_dz_loss / static_dz_pairs)
        return loss
