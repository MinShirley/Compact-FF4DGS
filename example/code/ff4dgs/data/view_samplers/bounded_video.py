"""Video view sampler with bounded temporal gaps and warm-up schedules."""

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from jaxtyping import Int64
from torch import Tensor

from ff4dgs.data.view_samplers.base import ViewSampler


@dataclass
class ViewSamplerBoundedVideoCfg:
    name: Literal["bounded_video"]
    min_context_views: int
    max_context_views: int
    min_target_views: int
    max_target_views: int
    gap: int  # Maximum gap between two consecutive sampled frames
    min_gap: int  # Minimum gap between consecutive frames
    warm_up_steps: int
    timestamp_scale_frames: float | None = None  # source frames per unit of the global timestamp
    total_views: int | None = None  # exact physical context+target views across all selected cameras
    min_cameras: int = 1  # Minimum number of cameras to sample per batch (1 = no randomization)
    max_cameras: int = 1  # Maximum (base) cameras; when < max, more time frames are sampled proportionally
    exclude_cameras: list[int] = field(default_factory=list)  # Camera counts to never sample
    # Unequal chunks: every chunk (A, N, N+1) draws its context frames per camera from chunk_frames,
    # keeping their sum <= max_context_frames; targets_per_chunk targets per camera and chunk.
    # None: total_views splits into 3 equal chunks.
    chunk_frames: list[int] | None = None
    max_context_frames: int | None = None
    # Chunks per sample with chunk_frames: A plus num_chunks - 1 consecutive chunks (3: A, N, N+1;
    # 4: A, N, N+1, N+2). Must match train.num_chunks.
    num_chunks: int = 3
    # Optional variable chunk count: each batch first draws a count uniformly from these (e.g. [3, 4])
    # and then a layout uniformly among that count's layouts (overrides num_chunks).
    chunk_count_choices: list[int] | None = None
    # Optional exact per-camera context budget: only layouts whose sizes sum to this are used.
    exact_context_frames: int | None = None
    targets_per_chunk: int = 2

    def require_timestamp_scale_frames(self) -> float:
        scale = self.timestamp_scale_frames
        if scale is None or not math.isfinite(scale) or scale <= 0:
            raise ValueError("timestamp_scale_frames must be positive and finite")
        return float(scale)


class ViewSamplerBoundedVideo(ViewSampler[ViewSamplerBoundedVideoCfg]):
    """View sampler for video datasets with bounded gaps between context views."""

    def get_current_gap(self) -> int:
        return self._warmup_schedule(self.cfg.min_gap, self.cfg.gap, self.cfg.warm_up_steps)

    def get_current_max_cameras(self) -> int:
        return self._warmup_schedule(self.cfg.min_cameras, self.cfg.max_cameras, self.cfg.warm_up_steps)

    def get_current_max_context_views(self) -> int:
        return self._warmup_schedule(self.cfg.min_context_views, self.cfg.max_context_views, self.cfg.warm_up_steps)

    def get_current_max_target_views(self) -> int:
        return self._warmup_schedule(self.cfg.min_target_views, self.cfg.max_target_views, self.cfg.warm_up_steps)

    def _sample_targets(
        self, index_context: Int64[Tensor, " view"], num_target_views: int, device: torch.device
    ) -> Int64[Tensor, " target_view"]:
        """A random, temporally ordered subset of the frames between the first and last context frame."""
        first_idx, last_idx = index_context[0].item(), index_context[-1].item()
        span = last_idx - first_idx + 1
        offsets = torch.randperm(span, device=device, generator=self.generator)[:min(num_target_views, span)]
        return first_idx + offsets.sort().values

    def sample(
        self,
        scene: str,
        num_context_views: int,
        num_frames: int,
        device: torch.device = torch.device("cpu"),
        num_target_views: int = 0,
        chunk_sizes: list[int] | None = None,
    ) -> tuple[Int64[Tensor, " context_view"], Int64[Tensor, " target_view"]]:
        """Random past anchor A plus consecutive chunks N and N+1, with 0 <= A < N and N >= 1.
        All chunks use one gap
        lattice; chunk N+1 starts at chunk N's last frame (shared boundary), so every time between
        the first and last context frame of a chunk pair lies inside a chunk. Each chunk gets its
        own targets between its first and last frame. Indices are per camera, chunk-major.

        chunk_sizes [A, N, N+1] (context frames per camera of each chunk, summing to
        num_context_views) allows unequal chunks; then A, N lie anywhere on the gap lattice."""
        self.cfg.require_timestamp_scale_frames()
        if chunk_sizes is not None:
            return self._sample_sizes(scene, [int(c) for c in chunk_sizes], num_context_views,
                                      num_target_views, num_frames, device)
        if num_context_views < 3 or num_context_views % 3:
            raise ValueError("context views per camera must split into 3 equal chunks")
        target_count = num_target_views or self.get_current_max_target_views()
        if target_count < 3 or target_count % 3:
            raise ValueError("target views per camera must split into 3 equal chunks")
        chunk_size, targets_per_chunk = num_context_views // 3, target_count // 3
        if chunk_size < 2:
            raise ValueError("chunks need at least 2 context frames per camera (shared boundary)")
        if self.cfg.min_gap < 1:
            raise ValueError("min_gap must be >= 1")
        stride = chunk_size - 1  # gaps between the starts of consecutive chunks
        max_gap = min(self.get_current_gap(), (num_frames - 1) // (2 * stride + chunk_size - 1))
        min_gap = max(self.cfg.min_gap, (targets_per_chunk - 1 + chunk_size - 2) // (chunk_size - 1))
        if max_gap < min_gap:
            raise ValueError(
                f"Not enough frames for scene={scene}: 3 chunks of {chunk_size} context/{targets_per_chunk} "
                f"target views at min_gap={self.cfg.min_gap} need more than {num_frames} frames"
            )
        gap = int(torch.randint(min_gap, max_gap + 1, (), device=device, generator=self.generator))
        # chunks k = 0 .. complete_chunks - 1 fit: k * stride + chunk_size - 1 <= (num_frames - 1) // gap
        complete_chunks = ((num_frames - 1) // gap - (chunk_size - 1)) // stride + 1
        n = int(torch.randint(1, complete_chunks - 1, (), device=device, generator=self.generator))
        a = int(torch.randint(n, (), device=device, generator=self.generator))
        offsets = torch.arange(chunk_size, device=device) * gap
        context = [k * stride * gap + offsets for k in (a, n, n + 1)]
        target = [self._sample_targets(indices, targets_per_chunk, device) for indices in context]
        return torch.cat(context), torch.cat(target)

    def _sample_sizes(self, scene: str, sizes: list[int], num_context_views: int, num_target_views: int,
                      num_frames: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """A, N, N+1[, N+2, ...] with their own frame counts; each chunk after N starts at the
        previous chunk's last frame, A ends at or before N's first frame (shared boundary allowed)."""
        k = len(sizes)
        if k < 3 or sum(sizes) != num_context_views or min(sizes) < 2:
            raise ValueError(f"chunk_sizes must be >= 3 chunks of >= 2 frames summing to {num_context_views}")
        target_count = num_target_views or self.get_current_max_target_views()
        if target_count < k or target_count % k:
            raise ValueError(f"target views per camera must split into {k} equal chunks")
        targets_per_chunk = target_count // k
        if self.cfg.min_gap < 1:
            raise ValueError("min_gap must be >= 1")
        span = sum(n - 1 for n in sizes)  # gaps from A's first to N+1's last frame, at the closest
        max_gap = min(self.get_current_gap(), (num_frames - 1) // span)
        min_gap = max([self.cfg.min_gap] + [-(-(targets_per_chunk - 1) // (n - 1)) for n in sizes])
        if max_gap < min_gap:
            raise ValueError(
                f"Not enough frames for scene={scene}: chunks {sizes} with {targets_per_chunk} targets "
                f"at min_gap={self.cfg.min_gap} need more than {num_frames} frames"
            )
        gap = int(torch.randint(min_gap, max_gap + 1, (), device=device, generator=self.generator))
        last = (num_frames - 1) // gap                       # last lattice index
        s0, rest = sizes[0], sizes[1:]
        n = int(torch.randint(s0 - 1, last - sum(size - 1 for size in rest) + 1, (), device=device,
                              generator=self.generator))
        a = int(torch.randint(0, n - (s0 - 1) + 1, (), device=device, generator=self.generator))
        starts, start = [a], n
        for size in rest:  # consecutive chunks share their boundary frame
            starts.append(start)
            start += size - 1
        context = [(start + torch.arange(size, device=device)) * gap for start, size in zip(starts, sizes)]
        target = [self._sample_targets(indices, targets_per_chunk, device) for indices in context]
        return torch.cat(context), torch.cat(target)
