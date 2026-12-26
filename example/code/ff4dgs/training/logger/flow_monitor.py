"""Monitoring only: the motion head's 2D flow against SEA-RAFT on a few context pairs.

Nothing here feeds a loss. The SEA-RAFT network is built lazily on first use and kept on a plain
Python object (not an nn.Module), so it never enters the Lightning module's state_dict,
checkpoints, DDP buckets or the optimizer. Everything runs under torch.no_grad() on detached
model outputs. The pseudo-GT preprocessing (sub-pixel zeroing, max_flow clamp, forward-backward
occlusion, moving-pixel threshold) and the compared model flow are those of the optical-flow loss
(ff4dgs/training/losses/optical_flow.py), so `flow_epe_moving` is measured on the loss's mask.
"""
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ff4dgs.training.losses.optical_flow import (
    LossOpticalFlowCfg, build_sea_raft, motion_head_flow, occlusion_visible, sea_raft_flow,
    zero_subpixel_flow,
)
from ff4dgs.training.logger.visualization.annotation import add_label
from ff4dgs.training.logger.visualization.color_map import apply_color_map_to_image
from ff4dgs.training.logger.visualization.layout import hcat, vcat
from ff4dgs.utils.chunks import chunk_sizes, chunk_starts
from ff4dgs.utils.flow_vis import colorize_fixed

TILE_MAX_SIDE = 256


@dataclass
class FlowMonitorResult:
    panel: Tensor                 # [3, H, W] in [0, 1]
    metrics: dict[str, float]     # flow_epe, flow_epe_moving (if any moving pixel), moving_fraction


class FlowMonitor:
    """Lazily owns a frozen SEA-RAFT; compares it with the motion head on up to `max_pairs` pairs."""

    def __init__(self, max_pairs: int, flow_range_px: float, flow_cfg: LossOpticalFlowCfg | None = None,
                 build_net: Callable[[str, torch.device], torch.nn.Module] | None = None) -> None:
        if max_pairs < 1 or not flow_range_px > 0:
            raise ValueError("flow_monitor needs max_pairs >= 1 and flow_range_px > 0")
        self.max_pairs = int(max_pairs)
        self.flow_range_px = float(flow_range_px)
        self.flow_cfg = flow_cfg if flow_cfg is not None else LossOpticalFlowCfg()
        self._build_net = build_net
        self.net: torch.nn.Module | None = None
        self.builds = 0

    def _ensure_net(self, device: torch.device) -> torch.nn.Module:
        if self.net is None:
            build = self._build_net if self._build_net is not None else build_sea_raft
            self.net = build(self.flow_cfg.raft_pretrained, device)
            self.builds += 1
        self.net.to(device).eval().requires_grad_(False)
        return self.net

    def select_pairs(self, num_views: int, num_cameras: int, chunks) -> list[tuple[int, int]]:
        """Consecutive context views (v, v+1) of chunk N (chunk index 1; 0 with one chunk), one per
        camera first, then the next frame pair of each camera, up to max_pairs."""
        frames = num_views // num_cameras
        sizes, starts = chunk_sizes(frames, chunks), chunk_starts(frames, chunks)
        order = [min(1, len(sizes) - 1)] + list(range(len(sizes)))
        chunk = next((k for k in order if sizes[k] >= 2), None)
        if chunk is None:
            return []
        pairs = [(c * frames + starts[chunk] + j, c * frames + starts[chunk] + j + 1)
                 for j in range(sizes[chunk] - 1) for c in range(num_cameras)]
        return pairs[:self.max_pairs]

    @torch.no_grad()
    def run(self, images: Tensor, num_cameras: int, chunks, optical_flow: dict | None,
            sample: int = 0) -> FlowMonitorResult | None:
        """images [B, V, 3, H, W] in [0, 1]; optical_flow is EncoderOutput.optical_flow."""
        if optical_flow is None or optical_flow.get("motion_flow_fwd") is None:
            return None
        pairs = self.select_pairs(images.shape[1], num_cameras, chunks)
        if not pairs:
            return None
        cfg = self.flow_cfg
        images = images[sample].detach().float()
        flow_fwd = optical_flow["motion_flow_fwd"][sample:sample + 1].detach().float()
        flow_bwd = optical_flow["motion_flow_bwd"][sample:sample + 1].detach().float()
        first = torch.stack([images[v1] for v1, _ in pairs])
        second = torch.stack([images[v2] for _, v2 in pairs])
        net = self._ensure_net(images.device)
        with torch.autocast(images.device.type, enabled=False):
            # Forward and reverse in one batch; the reverse is only used for occlusion.
            raft = sea_raft_flow(net, torch.cat([first, second]), torch.cat([second, first])).float()
        raft = zero_subpixel_flow(raft.permute(0, 2, 3, 1))           # [2P, H, W, 2]
        count = len(pairs)
        rows, epe_sum, epe_n, moving_sum, moving_n = [], 0.0, 0, 0.0, 0
        for i, (v1, v2) in enumerate(pairs):
            target = raft[i].clamp(-cfg.max_flow, cfg.max_flow)
            visible = (occlusion_visible(target, raft[count + i], cfg.occlusion_threshold)
                       if cfg.occlusion_aware else torch.ones_like(target[..., 0], dtype=torch.bool))
            moving = visible & (target.norm(dim=-1) > cfg.flow_threshold)
            pred = motion_head_flow(flow_fwd, flow_bwd, 0, v1, v2)
            epe = (pred - target).norm(dim=-1)
            epe_sum, epe_n = epe_sum + float(epe[visible].sum()), epe_n + int(visible.sum())
            moving_sum, moving_n = moving_sum + float(epe[moving].sum()), moving_n + int(moving.sum())
            rows.append(self._row(images[v1], images[v2], target, pred, epe, visible, v1, v2, num_cameras,
                                  images.shape[0]))
        metrics = {"moving_fraction": moving_n / max(1, count * target.shape[0] * target.shape[1])}
        if epe_n:
            metrics["flow_epe"] = epe_sum / epe_n
        if moving_n:
            metrics["flow_epe_moving"] = moving_sum / moving_n
        title = (f"flow monitor (not trained): RAFT vs motion-head flow | colour range "
                 f"{self.flow_range_px:g}px | EPE 0..{self.flow_range_px:g}px, occluded grey")
        return FlowMonitorResult(add_label(vcat(*rows), title, font_size=14), metrics)

    def colorize(self, raft: Tensor, model: Tensor) -> tuple[Tensor, Tensor]:
        """Both flows ([H, W, 2], px) in the same fixed colour range."""
        images = colorize_fixed(torch.stack([raft, model]).permute(0, 3, 1, 2), self.flow_range_px)
        images = images.float().div(255).to(raft.device)
        return images[0], images[1]

    def _row(self, image1, image2, target, pred, epe, visible, v1, v2, num_cameras, num_views) -> Tensor:
        frames = num_views // num_cameras
        raft_rgb, model_rgb = self.colorize(target, pred)
        error = apply_color_map_to_image((epe / self.flow_range_px).clamp(0, 1), "magma")
        error = torch.where(visible[None], error, torch.full_like(error, 0.5))
        cam, t = divmod(v1, frames)
        tiles = [(image1, f"cam{cam} frame {t}"), (image2, f"cam{cam} frame {v2 % frames}"),
                 (raft_rgb, "SEA-RAFT"), (model_rgb, "motion head"), (error, "EPE")]
        return hcat(*(add_label(_resize(img.clamp(0, 1)), label, font_size=12) for img, label in tiles))


def _resize(image: Tensor) -> Tensor:
    height, width = image.shape[-2:]
    scale = min(1.0, TILE_MAX_SIDE / max(height, width))
    if scale == 1.0:
        return image
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    return F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
