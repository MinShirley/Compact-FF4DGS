"""Wall-clock throughput measured against completed optimizer steps."""

import time
from typing import Any

from lightning.pytorch import Callback, LightningModule, Trainer


class StepTimer(Callback):
    """Log session elapsed time and average/recent seconds per optimizer step.

    Timing starts after sanity validation. Wall time includes data loading,
    validation, checkpointing and media generation during training. A resumed
    fit gets a new clock and divides by steps completed in this fit only.
    """

    def __init__(self, every_n_steps: int = 10) -> None:
        super().__init__()
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be positive")
        self.every_n_steps = every_n_steps
        self._start_time: float | None = None
        self._start_unix_s = 0.0
        self._start_step = 0
        self._last_time = 0.0
        self._last_step = 0

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not trainer.is_global_zero:
            return
        self._start_time = self._last_time = time.perf_counter()
        self._start_unix_s = time.time()
        self._start_step = self._last_step = trainer.global_step
        self._log(
            trainer,
            {
                "perf/train_start_unix_s": self._start_unix_s,
                "perf/elapsed_s": 0.0,
            },
        )

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not trainer.is_global_zero or self._start_time is None:
            return
        step = trainer.global_step
        # Accumulation-only batches do not advance the optimizer step.
        if step <= self._last_step:
            return
        if step == self._start_step + 1 or step % self.every_n_steps == 0:
            self._log_timing(trainer)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.is_global_zero and self._start_time is not None:
            self._log_timing(trainer)

    def _log_timing(self, trainer: Trainer) -> None:
        assert self._start_time is not None
        now = time.perf_counter()
        elapsed = now - self._start_time
        steps = trainer.global_step - self._start_step
        # Repeat session metadata so it survives skipped overlapping history
        # when resuming an older checkpoint into the same W&B run.
        metrics = {
            "perf/elapsed_s": elapsed,
            "perf/train_start_unix_s": self._start_unix_s,
            "perf/session_start_step": float(self._start_step),
        }
        if steps > 0 and elapsed > 0:
            metrics["perf/seconds_per_step"] = elapsed / steps
            metrics["perf/steps_per_second"] = steps / elapsed
        interval_steps = trainer.global_step - self._last_step
        interval_s = now - self._last_time
        if interval_steps > 0 and interval_s > 0:
            metrics["perf/interval_seconds_per_step"] = interval_s / interval_steps
            metrics["perf/interval_steps_per_second"] = interval_steps / interval_s
        self._log(trainer, metrics)
        self._last_time = now
        self._last_step = trainer.global_step

    @staticmethod
    def _log(trainer: Trainer, metrics: dict[str, float]) -> None:
        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=trainer.global_step)
