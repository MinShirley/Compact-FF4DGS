"""LightningDataModule wiring together datasets, samplers, and dataloaders."""

import itertools
import multiprocessing
import queue
import random
import threading
from dataclasses import dataclass
from functools import partial
from typing import cast

import numpy as np
import torch
from torch import Generator
from torch.utils.data import DataLoader, DistributedSampler, BatchSampler
from lightning.pytorch import LightningDataModule

from ff4dgs.utils.step_tracker import StepTracker
from ff4dgs.utils.distributed import get_world_size, get_rank
from ff4dgs.data import DatasetCfgWrapper, get_dataset
from ff4dgs.data.types import BatchedExample, UnbatchedExample
from ff4dgs.data.timing import BatchWaitStats, TimedBatchIterator


def worker_init_fn(_: int, *, torch_threads=1, opencv_threads=1, blas_threads=1) -> None:
    info = torch.utils.data.get_worker_info()
    if info is None:
        return  # num_workers=0 must leave the trainer's threads and environment alone.
    from ff4dgs.data.worker_threads import configure_worker_threads
    configure_worker_threads(torch_threads, opencv_threads, blas_threads)
    # Each worker gets a unique seed to avoid identical augmentations across workers.
    seed = int(info.seed) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)


def collate_fn(batch: list[UnbatchedExample]) -> BatchedExample:
    result = {}
    for k in batch[0]:
        if isinstance(batch[0][k], dict):
            result[k] = {
                kk: torch.stack([b[k][kk] for b in batch]) for kk in batch[0][k]
                if kk != "temporal_frame" or all(kk in b[k] for b in batch)
            }
        else:
            result[k] = [b[k] for b in batch]
    return cast(BatchedExample, result)


@dataclass
class DataLoaderStageCfg:
    batch_size: int
    num_workers: int
    persistent_workers: bool
    seed: int | None  # None: non-deterministic
    worker_torch_threads: int | None = 1
    worker_opencv_threads: int | None = 1
    worker_blas_threads: int | None = 1
    # num_workers == 0 only: build up to this many batches ahead in one background
    # thread of the main process (no fork, no dataset copy). OpenCV decode/remap and
    # tensor conversion release the GIL, so loading overlaps the training step.
    # A single producer keeps batch order and the per-dataset VideoCapture pool
    # single-threaded. 0 = synchronous loading (previous behaviour).
    prefetch_batches: int = 0


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg
    val: DataLoaderStageCfg


class _ThreadPrefetchIterator:
    """Run a single-process DataLoader iterator in one daemon thread, `depth` batches ahead."""

    _END = object()

    def __init__(self, source, depth: int, stats: BatchWaitStats | None = None) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._done = False
        self._stats = stats
        self._thread = threading.Thread(
            target=self._produce, args=(source,), name="ff4dgs-batch-prefetch", daemon=True
        )
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self, source) -> None:
        try:
            for batch in source:
                if not self._put((batch, None)):
                    return
        except BaseException as exc:  # forwarded to the consumer thread
            self._put((self._END, exc))
            return
        self._put((self._END, None))

    def __iter__(self):
        return self

    def __next__(self):
        if self._stats is None:
            return self._next_batch()
        return self._stats.measure_next(self._next_batch)

    def _next_batch(self):
        if self._done:
            raise StopIteration
        item, exc = self._queue.get()
        if item is self._END:
            self._done = True
            if exc is not None:
                raise exc
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop.set()

    def __del__(self) -> None:
        self._stop.set()


class _WorkerSafeDataLoader(DataLoader):
    """Quiesce parent CPU pools before fork, then restore the trainer settings.

    Sanity validation may initialize these pools before the training iterator.
    Forking their live threads can leave child workers waiting on inherited locks.
    With num_workers == 0 and prefetch_batches > 0, batches are built in a
    background thread instead (see _ThreadPrefetchIterator).
    """

    prefetch_batches: int = 0
    batch_wait_stats: BatchWaitStats | None = None

    def __iter__(self):
        if not self.num_workers and self.prefetch_batches > 0:
            return _ThreadPrefetchIterator(
                super().__iter__(), self.prefetch_batches, stats=self.batch_wait_stats
            )
        context = self.multiprocessing_context
        method = context.get_start_method() if context is not None else multiprocessing.get_start_method()
        if (not self.num_workers or method != "fork"
                or (self.persistent_workers and self._iterator is not None)):
            source = super().__iter__()
        else:
            import cv2
            parent_torch, parent_cv = torch.get_num_threads(), cv2.getNumThreads()
            try:
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                source = super().__iter__()
            finally:
                cv2.setNumThreads(parent_cv)
                torch.set_num_threads(parent_torch)
        return TimedBatchIterator(source, self.batch_wait_stats) if self.batch_wait_stats is not None else source


class DataSampler(BatchSampler):
    """
    Batch sampler that synchronizes sampling across distributed workers.

    Randomly draws the number of cameras, context views, and target views using
    a shared seeded RNG. Yields batches of index tuples:
    (dataset_index, num_context, num_target, num_cameras, height, width, sample_seed).

    With `global_step` (training), batch g of the run (g = optimizer steps done, one batch per
    step) is a pure function of (seed, g, rank): epoch g // len(self), position g % len(self), the
    camera count / shape from (seed, g) on every rank, and a per-sample seed for the dataset's
    random streams. An iterator starts at the current global step, so a run resumed from a
    checkpoint continues the exact batch sequence instead of restarting its epoch.
    """

    SEED_OFFSET_MULTIPLIER = 100

    def __init__(self, dataset, batch_size: int, world_size: int = 1, rank: int = 0, seed: int = 42, sampler=None,
                 global_step=None):
        self.dataset = dataset
        self.seed = seed
        self.rank = rank
        self.global_step = global_step  # callable -> optimizer steps done, or None (epoch-seeded)
        self.batch_size = batch_size
        self.drop_last = True  # read by DataLoader when batch_sampler is provided
        self.rng = random.Random()
        self.view_sampler = dataset.view_sampler

        vs_cfg = dataset.cfg.view_sampler
        self.min_cam = vs_cfg.min_cameras
        self.max_cam = vs_cfg.max_cameras
        self.min_context = vs_cfg.min_context_views
        self.max_context = vs_cfg.max_context_views
        self.min_target = vs_cfg.min_target_views
        self.max_target = vs_cfg.max_target_views
        self.excluded_cameras = set(getattr(vs_cfg, "exclude_cameras", []) or [])

        self._dist_sampler = sampler if sampler is not None else DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=False
        )
        self.set_epoch(seed)

    def set_epoch(self, epoch: int) -> None:
        """Tie the RNG seed to the epoch so all distributed workers agree."""
        if hasattr(self._dist_sampler, "set_epoch"):
            self._dist_sampler.set_epoch(epoch)
        self.epoch = epoch
        self.rng.seed(epoch * self.SEED_OFFSET_MULTIPLIER)

    @property
    def current_max_cameras(self) -> int:
        if hasattr(self.view_sampler, "get_current_max_cameras"):
            return self.view_sampler.get_current_max_cameras()
        return self.max_cam

    @property
    def current_max_context_views(self) -> int:
        if hasattr(self.view_sampler, "get_current_max_context_views"):
            return self.view_sampler.get_current_max_context_views()
        return self.max_context

    @property
    def current_max_target_views(self) -> int:
        if hasattr(self.view_sampler, "get_current_max_target_views"):
            return self.view_sampler.get_current_max_target_views()
        return self.max_target

    def _sample_num_cameras(self) -> int:
        if self.max_cam <= 1:
            return 1
        eligible_cams = [
            cam for cam in range(self.min_cam, self.current_max_cameras + 1)
            if cam not in self.excluded_cameras
        ]
        return self.rng.choice(eligible_cams) if eligible_cams else self.min_cam

    def _sample_view_count(self, min_views: int, max_views: int, scale: float) -> int:
        """Scales the max views and samples a random view count."""
        scaled_max = max(min_views, round(max_views * scale))
        return self.rng.randint(min_views, scaled_max)

    def _sample_image_shape(self) -> tuple[int, int]:
        """Sample a patch-aligned landscape/square shape for one local batch."""
        height, width = self.dataset.cfg.input_image_shape
        ratio_range = getattr(self.dataset.cfg, "aspect_ratio_range", None)
        if not ratio_range:
            return height, width
        if len(ratio_range) != 2 or not 0 < ratio_range[0] <= ratio_range[1] <= 1:
            raise ValueError("aspect_ratio_range must be [min_h_over_w, max_h_over_w] within (0, 1]")
        ratio = self.rng.uniform(*ratio_range)
        # DA3/NoPo4D uses 14-pixel patches.  Quantization avoids partial patches
        # while retaining the requested [0.5, 1.0] aspect-ratio distribution.
        patch = 14
        sampled_height = max(patch, round((width * ratio) / patch) * patch)
        sampled_height = min(height, sampled_height)
        return sampled_height, width

    def _sample_view_counts(self, num_cameras: int) -> tuple[int, int]:
        """Return synchronized context/target counts for one selected camera set."""
        total_views = getattr(self.view_sampler.cfg, "total_views", None)
        if total_views is None:
            view_scale = max(1, self.max_cam) / num_cameras
            return (
                self._sample_view_count(self.min_context, self.current_max_context_views, view_scale),
                self._sample_view_count(self.min_target, self.current_max_target_views, view_scale),
            )
        if total_views % num_cameras:
            raise ValueError(
                f"total_views={total_views} is not divisible by num_cameras={num_cameras}; "
                "exclude this camera count or use a padded/ragged model layout."
            )
        per_camera = total_views // num_cameras
        if per_camera < 2:
            raise ValueError("total_views must provide at least one context and one target view per camera")
        # Keep camera-major tensors rectangular and the two loss sides balanced.
        num_context = per_camera // 2
        num_target = per_camera - num_context
        if num_context % 3 or num_target % 3:
            raise ValueError("total_views must give 3 equal context/target chunks per camera")
        return num_context, num_target

    def _chunk_layouts(self, k: int | None = None) -> list[tuple[int, ...]]:
        """Allowed (A, N, N+1, ...) context frames per camera for unequal chunks, in a fixed order."""
        cfg = self.view_sampler.cfg
        k = k or getattr(cfg, "num_chunks", 3)
        exact = getattr(cfg, "exact_context_frames", None)
        limit = exact or cfg.max_context_frames or k * max(cfg.chunk_frames)
        layouts = [sizes for sizes in itertools.product(sorted(cfg.chunk_frames), repeat=k)
                   if (sum(sizes) == exact if exact else sum(sizes) <= limit)]
        if not layouts:
            raise ValueError(f"no chunk layout of {k} chunks from {cfg.chunk_frames} fits the context budget")
        return layouts

    def _sample_layout(self) -> tuple[int, ...]:
        """Chunk count first (uniform over chunk_count_choices, if set), then a uniform layout of that
        count; the shared rng keeps every rank on the same layout."""
        choices = getattr(self.view_sampler.cfg, "chunk_count_choices", None)
        k = self.rng.choice(list(choices)) if choices else None
        return self.rng.choice(self._chunk_layouts(k))

    def _batch(self, batch_indices: list[int], sample_seeds: list[int] | None = None,
               step: int | None = None) -> list[tuple]:
        num_cameras = self._sample_num_cameras()
        image_shape = self._sample_image_shape()
        num_context, num_target = self._sample_view_counts(num_cameras)
        layout = ()
        if getattr(self.view_sampler.cfg, "chunk_frames", None):
            sizes = self._sample_layout()  # same on every rank
            num_context, num_target = sum(sizes), len(sizes) * self.view_sampler.cfg.targets_per_chunk
            layout = (tuple(sizes),)
        if sample_seeds is None and not layout:
            return [(idx, num_context, num_target, num_cameras, *image_shape) for idx in batch_indices]
        seeds = sample_seeds if sample_seeds is not None else [None] * len(batch_indices)
        return [(idx, num_context, num_target, num_cameras, *image_shape, seed, step, *layout)
                for idx, seed in zip(batch_indices, seeds)]

    def __iter__(self):
        """
        Yield batches of index tuples. Total frames per batch are kept
        roughly constant by scaling view counts inversely to camera counts.
        """
        if self.global_step is None:
            it = iter(self._dist_sampler)
            for batch_indices in iter(lambda: list(itertools.islice(it, self.batch_size)), []):
                yield self._batch(batch_indices, None)
            return
        # Step-indexed: start where the run stands (a fresh epoch, or mid-epoch after a resume).
        num_batches = -(-len(self._dist_sampler) // self.batch_size)
        start = int(self.global_step())
        epoch, offset = divmod(start, num_batches)
        if hasattr(self._dist_sampler, "set_epoch"):
            self._dist_sampler.set_epoch(epoch)
        self.epoch = epoch
        indices = list(self._dist_sampler)
        for position in range(offset, num_batches):
            g = epoch * num_batches + position
            self.rng.seed(self.seed * 1_000_003 + g)  # same on every rank
            self.view_sampler.step_override = g       # warm-up of camera counts at this batch's step
            batch_indices = indices[position * self.batch_size:(position + 1) * self.batch_size]
            seeds = [int(np.random.SeedSequence([self.seed, g, self.rank, k]).generate_state(1)[0])
                     for k in range(len(batch_indices))]
            yield self._batch(batch_indices, seeds, g)

    def __len__(self) -> int:
        return len(self._dist_sampler)


class DataModule(LightningDataModule):
    def __init__(
        self,
        dataset_cfgs: list[DatasetCfgWrapper],
        data_loader_cfg: DataLoaderCfg,
        step_tracker: StepTracker | None = None,
        global_rank: int = 0,
    ) -> None:
        super().__init__()
        self.dataset_cfgs = dataset_cfgs
        self.data_loader_cfg = data_loader_cfg
        self.step_tracker = step_tracker
        self.global_rank = global_rank
        self.train_generator = self._init_generator(data_loader_cfg.train)
        self.val_generator = self._init_generator(data_loader_cfg.val)

    def _init_generator(self, cfg: DataLoaderStageCfg) -> Generator | None:
        if cfg.seed is None:
            return None
        g = Generator()
        g.manual_seed(cfg.seed + self.global_rank) # each gpu gets a different random augmentation
        return g

    def _make_loader(self, stage: str, cfg: DataLoaderStageCfg, generator: Generator | None) -> DataLoader:
        dataset = get_dataset(
            self.dataset_cfgs, stage, self.step_tracker,
            generator=generator,
        )
        step = (lambda: self.trainer.global_step if self.trainer is not None else 0) if stage == "train" else None
        sampler = DataSampler(dataset, batch_size=cfg.batch_size, world_size=get_world_size(), rank=get_rank(),
                              seed=cfg.seed if cfg.seed is not None else 42, global_step=step)
        loader = _WorkerSafeDataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=cfg.num_workers,
            generator=generator,
            worker_init_fn=partial(worker_init_fn, torch_threads=cfg.worker_torch_threads,
                                   opencv_threads=cfg.worker_opencv_threads,
                                   blas_threads=cfg.worker_blas_threads),
            collate_fn=collate_fn,
            persistent_workers=cfg.persistent_workers if cfg.num_workers > 0 else False,
        )
        loader.prefetch_batches = max(0, int(cfg.prefetch_batches))
        if stage == "train":
            loader.batch_wait_stats = BatchWaitStats()
        sampler.set_epoch(0)
        return loader

    def train_dataloader(self) -> DataLoader:
        self.train_loader = self._make_loader("train", self.data_loader_cfg.train, self.train_generator)
        return self.train_loader

    def val_dataloader(self) -> DataLoader:
        self.val_loader = self._make_loader("val", self.data_loader_cfg.val, self.val_generator)
        return self.val_loader
