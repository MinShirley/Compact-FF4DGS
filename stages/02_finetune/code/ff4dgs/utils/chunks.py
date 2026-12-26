"""Splitting a camera-major multi-view window into time chunks.

Views are camera-major, (camera, frame), with frames in time order. `chunks` is either a chunk
count (equal chunks of frames_per_camera / count frames) or the list of frames per camera of every
chunk (e.g. [2, 3, 3]); chunk k holds the next sizes[k] frames of every camera, again camera-major.
"""
import dataclasses

import torch
from torch import Tensor


def chunk_sizes(frames: int, chunks) -> list[int]:
    """Frames per camera of every chunk, from a chunk count or an explicit size list."""
    if isinstance(chunks, int):
        assert frames % chunks == 0, f"{frames} frames per camera do not split into {chunks} chunks"
        return [frames // chunks] * chunks
    sizes = [int(s) for s in chunks]
    assert sum(sizes) == frames and min(sizes) > 0, (frames, sizes)
    return sizes


def chunk_starts(frames: int, chunks) -> list[int]:
    """Per-camera frame index of the first frame of every chunk."""
    sizes = chunk_sizes(frames, chunks)
    return [sum(sizes[:k]) for k in range(len(sizes))]


def chunk_view_indices(num_views: int, num_cameras: int, chunks) -> list[list[int]]:
    frames = num_views // num_cameras
    assert frames * num_cameras == num_views, (num_views, num_cameras)
    sizes, starts = chunk_sizes(frames, chunks), chunk_starts(frames, chunks)
    return [[c * frames + s + j for c in range(num_cameras) for j in range(n)] for s, n in zip(starts, sizes)]


def view_chunk_ids(num_views: int, num_cameras: int, num_chunks) -> list[int]:
    """Chunk index of every view, in the original (camera-major) order."""
    ids = [0] * num_views
    for k, idx in enumerate(chunk_view_indices(num_views, num_cameras, num_chunks)):
        for v in idx:
            ids[v] = k
    return ids


def cat_views(parts: list[Tensor | None], order: Tensor) -> Tensor | None:
    """Concatenate per-chunk [B, V_k, ...] tensors and put the views back in the original order."""
    if any(p is None for p in parts):
        return None
    return torch.cat(parts, dim=1)[:, order]


def cat_gaussians(parts):
    """Concatenate Gaussians of several chunks along the Gaussian axis."""
    first = parts[0]
    values = {}
    for f in dataclasses.fields(first):
        items = [getattr(p, f.name) for p in parts]
        values[f.name] = None if any(i is None for i in items) else torch.cat(items, dim=1)
    return type(first)(**values)


def slice_gaussians(gaussians, start: int, end: int, batch: slice = slice(None)):
    """Gaussians [start, end) of every batch element in `batch` (all fields are [B, G, ...])."""
    values = {}
    for f in dataclasses.fields(gaussians):
        item = getattr(gaussians, f.name)
        values[f.name] = None if item is None else item[batch, start:end]
    return type(gaussians)(**values)


def target_chunk_ids(context_ts: Tensor | None, target_ts: Tensor | None, num_cameras: int,
                     num_chunks) -> Tensor:
    """Chunk of every target view, [B, V_target]: the last chunk of the target's camera whose first
    context timestamp is not after the target time (0 before the first chunk). Targets sampled
    inside a chunk's span get that chunk; a target between two chunks gets the earlier one."""
    if target_ts is None:
        raise ValueError("target_chunk_ids needs target timestamps")
    b, v_t = target_ts.shape
    if (num_chunks if isinstance(num_chunks, int) else len(num_chunks)) <= 1:
        return torch.zeros(b, v_t, dtype=torch.long, device=target_ts.device)
    if context_ts is None:
        raise ValueError("target_chunk_ids needs context timestamps for num_chunks > 1")
    v_c = context_ts.shape[1]
    assert v_c % num_cameras == 0 and v_t % num_cameras == 0, (v_c, v_t, num_cameras)
    first = chunk_starts(v_c // num_cameras, num_chunks)
    starts = context_ts.reshape(b, num_cameras, -1)[..., first]                   # [B, C, K]
    tgt = target_ts.reshape(b, num_cameras, -1)                                  # [B, C, T]
    ids = (tgt[..., None] >= starts[:, :, None, :]).sum(-1) - 1
    return ids.clamp_min(0).reshape(b, v_t)


def chunk_first_view(view_chunk: Tensor, num_cameras: int, context_views: int, num_chunks) -> Tensor:
    """Context view index of the first frame of (view's camera, view's chunk), [B, V].
    `view_chunk` [B, V] is camera-major with V divisible by num_cameras."""
    b, v = view_chunk.shape
    per_cam, frames = v // num_cameras, context_views // num_cameras
    cam = torch.arange(v, device=view_chunk.device) // per_cam
    starts = torch.tensor(chunk_starts(frames, num_chunks), device=view_chunk.device)
    return cam[None] * frames + starts[view_chunk]


def render_by_chunk(decoder, gaussians, chunk_counts: list[int] | None, view_chunk: Tensor | None,
                    extrinsics: Tensor, intrinsics: Tensor, image_shape: tuple[int, int],
                    ts: Tensor | None = None, cumulative: bool = False):
    """Render each view only with the Gaussians of its own chunk (`cumulative`: of chunks 0..own,
    the temporal bank of train.temporal_bank_gs_select).

    `chunk_counts`: Gaussians per chunk in the concatenation order of the encoder; `view_chunk`
    [B, V]: chunk of every view. With one chunk (or None) this is a single decoder call."""
    if chunk_counts is None or len(chunk_counts) <= 1 or view_chunk is None:
        return decoder(gaussians=gaussians, extrinsics=extrinsics, intrinsics=intrinsics,
                       image_shape=image_shape, ts=ts)
    assert sum(chunk_counts) == gaussians.means.shape[1], (chunk_counts, gaussians.means.shape)
    offsets = [0]
    for n in chunk_counts:
        offsets.append(offsets[-1] + n)
    B, V = extrinsics.shape[:2]
    colors, depths, alphas, positions = [], [], [], []
    for b in range(B):
        for k in range(len(chunk_counts)):
            idx = (view_chunk[b] == k).nonzero().squeeze(-1)
            if idx.numel() == 0:
                continue
            current = slice_gaussians(gaussians, 0 if cumulative else offsets[k], offsets[k + 1], slice(b, b + 1))
            if cumulative:
                from ff4dgs.model.intra_gs_select import take_sample
                current = take_sample(current, 0, current.valid_mask[0] if current.valid_mask is not None
                                      else torch.ones(current.means.shape[1], device=current.means.device, dtype=torch.bool))
            out = decoder(
                gaussians=current,
                extrinsics=extrinsics[b:b + 1, idx], intrinsics=intrinsics[b:b + 1, idx],
                image_shape=image_shape, ts=None if ts is None else ts[b:b + 1, idx],
            )
            colors.append(out.color[0]); depths.append(out.depth); alphas.append(out.alpha)
            positions.append(b * V + idx)
    order = torch.cat(positions).argsort()
    def merge(parts):
        if any(p is None for p in parts):
            return None
        return torch.cat([p[0] for p in parts])[order].reshape(B, V, *parts[0].shape[2:])
    color = torch.cat(colors)[order].reshape(B, V, *colors[0].shape[1:])
    return type(out)(color=color, depth=merge(depths), alpha=merge(alphas))
