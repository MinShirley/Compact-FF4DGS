"""Low-frequency rank-local loader wait and host wall-clock throughput metrics."""

import time

import torch
import torch.distributed as dist
from lightning.pytorch import Callback


class PipelineTimer(Callback):
    """Gather one small tensor every 100 optimizer steps; only rank zero logs.

    Step time is host wall time, not CUDA kernel time. It includes loader waits,
    logging, validation and checkpoint work between completed optimizer steps.
    No per-batch CUDA events or device synchronization are introduced. Partial
    windows at fit end are intentionally not flushed with a new collective.
    """

    def __init__(self, every_n_steps: int = 100):
        super().__init__()
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be positive")
        self.every_n_steps = every_n_steps
        self._stats = None
        self._last_step = 0
        self._last_time = 0.0
        self._step_count = 0
        self._step_total = 0.0
        self._step_max = 0.0

    def on_train_start(self, trainer, pl_module):
        loader = getattr(trainer.datamodule, "train_loader", None)
        self._stats = getattr(loader, "batch_wait_stats", None)
        if self._stats is not None:
            self._stats.reset()
        self._last_step = int(trainer.global_step)
        self._last_time = time.perf_counter()
        self._step_count = 0
        self._step_total = self._step_max = 0.0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if step <= self._last_step:
            return  # Include accumulated microbatches in the next completed step.
        now = time.perf_counter()
        duration = now - self._last_time
        self._step_count += step - self._last_step
        self._step_total += duration
        self._step_max = max(self._step_max, duration)
        self._last_time, self._last_step = now, step
        if step % self.every_n_steps:
            return
        waits = self._stats.snapshot() if self._stats is not None else (0, 0.0, 0.0)
        # Fixed shape and cadence on every rank, including ranks with no wait samples.
        distributed = dist.is_available() and dist.is_initialized()
        device = pl_module.device if distributed and dist.get_backend() == "nccl" else "cpu"
        local = torch.tensor(
            [*waits, self._step_count, self._step_total, self._step_max],
            dtype=torch.float64, device=device,
        )
        if distributed:
            gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, local)
        else:
            gathered = [local]
        if trainer.is_global_zero:
            metrics = self._metrics(torch.stack(gathered).cpu().tolist())
            for logger in trainer.loggers:
                logger.log_metrics(metrics, step=step)
        if self._stats is not None:
            self._stats.reset()
        self._step_count = 0
        self._step_total = self._step_max = 0.0
        # Keep last_time at the batch end so collection/log overhead counts next window.

    @staticmethod
    def _metrics(rows):
        metrics = {}
        rank_step_ms = []
        rank_fractions = []
        for rank, (count, wait_total, wait_max, steps, wall, step_max) in enumerate(rows):
            suffix = f"/rank{rank}"
            metrics["perf/data_wait_samples" + suffix] = count
            if count > 0:
                metrics["perf/data_wait_ms" + suffix] = 1000 * wait_total / count
                metrics["perf/data_wait_max_ms" + suffix] = 1000 * wait_max
            if steps > 0 and wall > 0:
                mean_ms = 1000 * wall / steps
                metrics["perf/step_ms" + suffix] = mean_ms
                metrics["perf/step_max_ms" + suffix] = 1000 * step_max
                rank_step_ms.append(mean_ms)
                if count > 0:
                    fraction = wait_total / wall
                    metrics["perf/data_wait_fraction" + suffix] = fraction
                    rank_fractions.append(fraction)
        if rank_step_ms:
            metrics["perf/step_ms"] = max(rank_step_ms)
        if rank_fractions:
            metrics["perf/data_wait_fraction"] = max(rank_fractions)
        return metrics
