"""Monitoring panel of the dense (pre-selection) motion and the GS selection keep mask.

One row per chunk (camera 0, middle context time of the chunk); columns:
  RGB | |velocity| fwd (pre-mask) | lifespan sqrt(cov_t) (pre-mask) | keep mask (white: kept).
Candidates are laid out (camera, time, y, x) on the stride grid of the Gaussian head.
"""
import torch
from torch import Tensor

from ff4dgs.training.logger.visualization.annotation import add_label
from ff4dgs.training.logger.visualization.color_map import apply_color_map_to_image
from ff4dgs.training.logger.visualization.layout import hcat, vcat
from ff4dgs.utils.chunks import chunk_view_indices


def _upsample(x: Tensor, height: int, width: int) -> Tensor:
    """[h, w] grid -> [height, width] (nearest)."""
    return torch.nn.functional.interpolate(x[None, None].float(), size=(height, width), mode="nearest")[0, 0]


@torch.no_grad()
def selection_motion_panel(images: Tensor, dense, keep_masks, num_cameras: int, num_chunks: int,
                           stride: int, sample: int = 0) -> tuple[Tensor, dict[str, float]]:
    """images [V, 3, H, W] (one sample); dense: pre-selection Gaussians [B, N]; keep_masks
    [chunk][sample] bool [count] or None. Returns (panel [3, h, w], scalars)."""
    views, _, height, width = images.shape
    offset = stride // 2
    gh, gw = len(range(offset, height, stride)), len(range(offset, width, stride))
    pixels = gh * gw
    chunks = chunk_view_indices(views, num_cameras, num_chunks)
    speed = dense.ms3_fwd[sample].float().norm(dim=-1) if dense.ms3_fwd is not None else None
    life = dense.cov_t[sample].float().clamp_min(0).sqrt() if dense.cov_t is not None else None
    scale = float(torch.quantile(speed[::max(1, speed.numel() // 100000)], .99).clamp_min(1e-6)) if speed is not None else 1.
    rows, start, scalars = [], 0, {"speed_p99": scale}
    for k, idx in enumerate(chunks):
        count = len(idx) * pixels
        times = len(idx) // num_cameras
        t = times // 2
        sl = slice(start + t * pixels, start + (t + 1) * pixels)  # camera 0, middle time
        tiles = [add_label(images[idx[t]].float().clamp(0, 1), f"chunk {k} rgb (cam0, t{t})")]
        if speed is not None:
            tiles.append(add_label(apply_color_map_to_image(_upsample(
                (speed[sl] / scale).reshape(gh, gw), height, width), "turbo"), f"|v| fwd /{scale:.3g}"))
        if life is not None:
            tiles.append(add_label(apply_color_map_to_image(_upsample(
                life[sl].reshape(gh, gw).clamp(max=1), height, width), "viridis"), "sqrt(cov_t) 0..1 chunk"))
        if keep_masks is not None:
            keep = keep_masks[k][sample][t * pixels:(t + 1) * pixels].reshape(gh, gw)
            tiles.append(add_label(_upsample(keep, height, width)[None].expand(3, -1, -1).to(images.device),
                                   f"kept {keep.float().mean():.2f}"))
            scalars[f"chunk{k}/keep_cam0_mid"] = float(keep.float().mean())
        rows.append(hcat(*tiles))
        start += count
    return vcat(*rows), scalars
