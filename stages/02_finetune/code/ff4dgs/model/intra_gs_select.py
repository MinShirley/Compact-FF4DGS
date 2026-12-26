"""Intra-chunk stage of the GS selection (used by ff4dgs/model/temporal_bank_select.py).

Context-only, leave-one-time-out: a candidate of context time k is kept when the render of the
chunk's other times misses its source pixel (mean abs RGB error > threshold, or accumulated alpha
< alpha_threshold), then an endpoint-interleaved recovery sweep re-adds pixels the kept set misses.
Masks are computed without gradients; gathering the original candidates preserves their
reconstruction gradients. No target RGB is consulted. Also hosts the batch helpers
(take_sample, compact_batch) shared by the selection and rendering code.
"""
from dataclasses import fields
import math

import torch
from torch.nn.functional import pad



def validate_selection_config(cfg):
    if not math.isfinite(cfg.intra_gs_select_threshold) or cfg.intra_gs_select_threshold < 0:
        raise ValueError("intra_gs_select_threshold must be finite and nonnegative")
    if cfg.intra_gs_select_warmup < 0:
        raise ValueError("intra_gs_select_warmup must be nonnegative")
    if cfg.intra_gs_select_recovery != "all":
        raise ValueError("intra_gs_select_recovery must be all")
    depth_t = getattr(cfg, "intra_gs_select_depth_threshold", 0.0)
    if not math.isfinite(depth_t) or depth_t < 0:
        raise ValueError("intra_gs_select_depth_threshold must be finite and nonnegative")
    structure_window = getattr(cfg, "intra_gs_select_structure_window", 7)
    if not isinstance(structure_window, int) or structure_window < 3 or structure_window % 2 != 1:
        raise ValueError("intra_gs_select_structure_window must be an odd integer >= 3")
    structure_t = getattr(cfg, "intra_gs_select_structure_threshold", 0.0)
    if not math.isfinite(structure_t) or structure_t < 0:
        raise ValueError("intra_gs_select_structure_threshold must be finite and nonnegative")
    alpha = getattr(cfg, "intra_gs_select_alpha_threshold", 0.0)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("intra_gs_select_alpha_threshold must be in [0, 1]")


def needs_gaussian(rendered, images, threshold, alpha_threshold, ref_depth=None, depth_threshold=0.0,
                   counts=None, structure_threshold=0.0, structure_window=7):
    """[1, V, H, W] pixels the rendered set fails: mean abs RGB error > threshold, or (if
    alpha_threshold > 0) accumulated alpha < alpha_threshold (holes, also where the GT is dark), or
    (if depth_threshold > 0) where alpha > 0.5 and the inverse depth disagrees with the reference
    (DA3) depth: |1/d_render - 1/d_ref| / median(1/d_ref) > depth_threshold (per view; far regions
    such as the sky have near-zero inverse depth in both and drop out), or (if structure_threshold > 0)
    where the local DSSIM (structure_window x structure_window box SSIM) exceeds structure_threshold.
    `counts` (dict) accumulates pixels flagged by RGB/alpha and those added only by depth / structure."""
    error = (rendered.color.float() - images.float()).abs().mean(dim=2)
    if not bool(torch.isfinite(error).all()):
        raise FloatingPointError("Nonfinite GS selection error")
    high = error > threshold
    if alpha_threshold > 0:
        if rendered.alpha is None:
            raise ValueError("Alpha selection needs a decoder that returns alpha")
        high |= rendered.alpha.float() < alpha_threshold
    if counts is not None:
        counts["rgb"] = counts.get("rgb", 0) + int(high.sum())
    if depth_threshold > 0:
        if ref_depth is None or rendered.depth is None or rendered.alpha is None:
            raise ValueError("Depth selection needs reference depth and a decoder returning depth and alpha")
        inv_ref = 1.0 / ref_depth.float().clamp_min(1e-6)
        inv_ren = 1.0 / rendered.depth.float().clamp_min(1e-6)
        scale = inv_ref.flatten(2).median(dim=2).values[..., None, None].clamp_min(1e-12)
        depth_high = ((inv_ren - inv_ref).abs() / scale > depth_threshold) & (rendered.alpha.float() > 0.5)
        if counts is not None:
            counts["depth_only"] = counts.get("depth_only", 0) + int((depth_high & ~high).sum())
        high = high | depth_high
    if structure_threshold > 0:
        # Local structure detects a missing silhouette/texture despite similar pixel colors.
        from torch.nn.functional import avg_pool2d
        shape = images.shape
        x = rendered.color.float().flatten(0, 1)
        y = images.float().flatten(0, 1)
        pool = lambda z: avg_pool2d(z, structure_window, stride=1, padding=structure_window // 2, count_include_pad=False)
        mx, my = pool(x), pool(y)
        vx = (pool(x * x) - mx.square()).clamp_min(0)
        vy = (pool(y * y) - my.square()).clamp_min(0)
        cov = pool(x * y) - mx * my
        similarity = ((2 * mx * my + .01**2) * (2 * cov + .03**2)
                      / ((mx.square() + my.square() + .01**2) * (vx + vy + .03**2)))
        structural = ((1 - similarity.clamp(-1, 1)) * .5).mean(1).reshape(shape[0], shape[1], shape[-2], shape[-1])
        need_structure = structural > structure_threshold
        if counts is not None:
            counts["structure_only"] = counts.get("structure_only", 0) + int((need_structure & ~high).sum())
        high = high | need_structure
    return high


def take_sample(gs, batch, mask):
    """Compact one sample, stripping any batch-padding mask."""
    return type(gs)(**{
        f.name: None if f.name == "valid_mask" or getattr(gs, f.name) is None
        else getattr(gs, f.name)[batch:batch + 1, mask]
        for f in fields(gs)
    })


def compact_batch(gs, masks):
    """Gather live tensors; pad variable-length samples only along the GS axis."""
    sizes = [int(m.sum()) for m in masks]
    maximum = max(sizes)
    values = {}
    for f in fields(gs):
        x = getattr(gs, f.name)
        if f.name == "valid_mask":
            values[f.name] = (torch.arange(maximum, device=gs.means.device)[None]
                              < torch.tensor(sizes, device=gs.means.device)[:, None])
        elif x is None:
            values[f.name] = None
        else:
            # t_span must remain nonzero even for padding; decoder removes padding.
            fill = 1.0 if f.name == "t_span" else 0.0
            values[f.name] = torch.cat([
                pad(x[b:b + 1, mask], (0, 0) * (x.ndim - 2) + (0, maximum - sizes[b]), value=fill)
                for b, mask in enumerate(masks)
            ], dim=0)
    return type(gs)(**values)


@torch.no_grad()
def select_chunk_masks(gs, images, timestamps, camera_pose, num_cameras, stride,
                       decoder, threshold, recovery, alpha_threshold=0.0, ref_depth=None,
                       depth_threshold=0.0, counts=None, structure_threshold=0.0, structure_window=7):
    if recovery != "all":
        raise ValueError("intra_gs_select_recovery must be all")
    bsz, views, _, height, width = images.shape
    if views % num_cameras:
        raise ValueError("Context views must be camera-major")
    times = views // num_cameras
    offset = stride // 2
    gh, gw = len(range(offset, height, stride)), len(range(offset, width, stride))
    pixels = gh * gw
    if gs.means.shape[1] != views * pixels:
        raise ValueError("Intra selection requires one candidate per sampled context pixel")
    clock = timestamps.reshape(bsz, num_cameras, times)
    if not torch.allclose(clock, clock[:, :1].expand_as(clock)):
        raise ValueError("Intra selection requires synchronized context cameras")
    if times > 1 and not bool((clock[:, :, 1:] > clock[:, :, :-1]).all()):
        raise ValueError("Intra selection requires increasing context times")
    masks, stats = [], []
    for b in range(bsz):
        unique = torch.zeros((num_cameras, times, pixels), device=images.device, dtype=torch.bool)
        if times == 1:
            unique.fill_(True)
            masks.append(unique.flatten())
            stats.append(dict(candidates=unique.numel(), unique=unique.numel(), recovery_added=0,
                              selected=unique.numel(), per_time=[unique.numel()]))
            continue

        def evaluate(k, bank):
            indices = torch.arange(num_cameras, device=images.device) * times + k
            current = take_sample(gs, b, bank.flatten())
            rendered = decoder(
                gaussians=current,
                extrinsics=camera_pose["extrinsic_c2w"][b:b + 1, indices],
                intrinsics=camera_pose["intrinsic"][b:b + 1, indices],
                image_shape=(height, width), ts=timestamps[b:b + 1, indices],
            )
            high = needs_gaussian(rendered, images[b:b + 1, indices], threshold, alpha_threshold,
                                  None if ref_depth is None else ref_depth[b:b + 1, indices],
                                  depth_threshold, counts, structure_threshold, structure_window)
            return high[0, :, offset::stride, offset::stride].reshape(num_cameras, pixels)

        for k in range(times):
            others = torch.ones_like(unique)
            others[:, k] = False
            unique[:, k] = evaluate(k, others)
        final = unique.clone()
        order = []
        for left in range((times + 1) // 2):
            right = times - 1 - left
            order.append(left)
            if right != left:
                order.append(right)
        for k in order:
            final[:, k] |= evaluate(k, final)
        n_unique, n_final = int(unique.sum()), int(final.sum())
        masks.append(final.flatten())
        stats.append(dict(candidates=final.numel(), unique=n_unique, recovery_added=n_final - n_unique,
                          selected=n_final, per_time=final.sum(dim=(0, 2)).tolist()))
    return masks, stats
