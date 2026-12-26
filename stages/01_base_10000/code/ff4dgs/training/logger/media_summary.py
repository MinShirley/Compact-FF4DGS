"""Compact media made from existing inputs and renders, without extra inference."""

from typing import Any

import torch
from ff4dgs.utils.chunks import chunk_starts, view_chunk_ids
import torch.nn.functional as F

from ff4dgs.training.logger.visualization.annotation import add_label
from ff4dgs.training.logger.visualization.layout import hcat, vcat
from ff4dgs.training.logger.visualizer import Visualizer


def _resize(image: torch.Tensor, max_side: int) -> torch.Tensor:
    height, width = image.shape[-2:]
    scale = min(1.0, max_side / max(height, width))
    return F.interpolate(
        image.float()[None],
        size=(max(1, round(height * scale)), max(1, round(width * scale))),
        mode="bilinear",
        align_corners=False,
    )[0].clamp(0, 1)


def context_overview(batch: Any, tile_size: int = 112, num_chunks=1) -> torch.Tensor:
    """One low-resolution image: rows are cameras, columns are context times."""
    images = batch["context"]["image"]
    timestamps = batch["context"].get("timestamp")
    cameras = int(batch["num_cameras"][0])
    frames = images.shape[1] // cameras
    rows = []
    for sample in range(images.shape[0]):
        for camera in range(cameras):
            tiles = []
            for frame in range(frames):
                view = camera * frames + frame
                chunk = view_chunk_ids(frames, 1, num_chunks)[frame] + 1
                label = (
                    f"c{chunk} t={timestamps[sample, view].item():.3f}"
                    if timestamps is not None
                    else f"c{chunk} frame={frame}"
                )
                tiles.append(
                    add_label(_resize(images[sample, view], tile_size), label, font_size=12)
                )
            row = add_label(hcat(*tiles), f"{batch['scene'][sample]} | view={camera}", font_size=14)
            rows.append(row)
    return add_label(vcat(*rows), "Context: rows=view, columns=time", font_size=16)


def concat_gallery(images: list[torch.Tensor], captions: list[str], columns: int) -> torch.Tensor:
    """Keep the view/time comparisons in one image instead of an index gallery."""
    tiles = [
        add_label(_resize(image, 512), " | ".join(caption.split(" | ")[-2:]), font_size=12)
        for image, caption in zip(images, captions)
    ]
    return vcat(*(hcat(*tiles[start : start + columns]) for start in range(0, len(tiles), columns)))


def coverage_panel(
    batch: Any, output: Any, key: str, frames_per_camera: int
) -> tuple[list[torch.Tensor], list[str]] | None:
    if getattr(output, "alpha", None) is None:
        return None
    indices = Visualizer._select_views(batch, key, frames_per_camera)
    alpha = output.alpha.flatten(0, 1)[indices].float().clamp(0, 1)
    return (
        [
            add_label(a[None].expand(3, -1, -1), "Alpha: black=empty, white=covered", font_size=14)
            for a in alpha
        ],
        [Visualizer._view_caption(batch, key, i) for i in indices],
    )


def target_video(
    batch: Any,
    output: Any,
    key: str,
    global_step: int,
    num_chunks: int | list[int] = 1,
    tile_size: int = 160,
    max_frames: int = 16,
) -> torch.Tensor | None:
    """GT/render movie with all cameras concatenated and time/chunk labels.

    Uses the existing rendered frames at their sampled times. The movie does
    not interpolate between timestamps or run the encoder/decoder again.
    """
    images = batch[key]["image"]
    timestamps = batch[key].get("timestamp")
    context_ts = batch["context"].get("timestamp")
    cameras = int(batch["num_cameras"][0])
    frames = images.shape[1] // cameras
    if frames < 2:
        return None
    positions = torch.linspace(0, frames - 1, min(frames, max_frames)).long().tolist()
    video_frames = []
    for frame in positions:
        views = []
        for sample in range(images.shape[0]):
            for camera in range(cameras):
                view = camera * frames + frame
                pair = hcat(
                    add_label(_resize(images[sample, view], tile_size), "GT", font_size=12),
                    add_label(
                        _resize(output.color[sample, view], tile_size), "Render", font_size=12
                    ),
                )
                label = f"step={global_step} view={camera}"
                if timestamps is not None:
                    timestamp = timestamps[sample, view].item()
                    label += f" t={timestamp:.3f}"
                    starts = chunk_starts(context_ts.shape[1] // cameras, num_chunks) if context_ts is not None else []
                    if len(starts) > 1:
                        ctx_frames = context_ts.shape[1] // cameras
                        boundaries = [
                            (
                                context_ts[sample, camera * ctx_frames + start - 1].item()
                                + context_ts[sample, camera * ctx_frames + start].item()
                            )
                            / 2
                            for start in starts[1:]
                        ]
                        label += (
                            f" chunk={1 + sum(timestamp >= boundary for boundary in boundaries)}"
                        )
                views.append(add_label(pair, label, font_size=12))
        columns = min(2, len(views))
        video_frames.append(
            vcat(*(hcat(*views[i : i + columns]) for i in range(0, len(views), columns)))
        )
    # A label wider than its tile widens the tile, and the label text changes with the timestamp:
    # pad every frame to the largest one before stacking.
    height = max(frame.shape[-2] for frame in video_frames)
    width = max(frame.shape[-1] for frame in video_frames)
    video_frames = [
        F.pad(frame, (0, width - frame.shape[-1], 0, height - frame.shape[-2]), value=1.0)
        for frame in video_frames
    ]
    movie = (torch.stack(video_frames).clamp(0, 1) * 255).to(torch.uint8)
    return F.pad(movie, (0, movie.shape[-1] % 2, 0, movie.shape[-2] % 2), value=255)
