"""Keep W&B history and media slider steps equal to optimizer global steps."""

from collections.abc import Mapping
from typing import Any

import wandb
from PIL import Image, ImageDraw, ImageFont
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import rank_zero_only, rank_zero_warn


class StepAlignedWandbLogger(WandbLogger):
    """Combine scalar and media events into one W&B history row per step.

    Lightning's batch-end callbacks see the completed optimizer step before
    the scalar logger emits the preceding training step. Keep that preceding
    step open too, then write rows in order. Repeated image/video lists from
    validation batches are concatenated into one image instead of exposing an
    image-index gallery or replacing earlier samples.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pending_metrics: dict[int, dict[str, Any]] = {}
        self._latest_step = 0
        self._last_flushed_step = -1
        self._resume_next_step: int | None = None
        self._resume_overlap_reported = False

    @rank_zero_only
    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        step = int(
            step if step is not None else metrics.get("trainer/global_step", self._latest_step)
        )
        if self._resume_next_step is None:
            next_step = self.experiment.step
            self._resume_next_step = next_step if isinstance(next_step, int) else 0
            self._last_flushed_step = self._resume_next_step - 1
        if step < self._resume_next_step:
            if not self._resume_overlap_reported:
                rank_zero_warn(
                    f"W&B history is already committed through step {self._resume_next_step - 1}. "
                    f"Skipping resumed logs from global_step={step} until global_step="
                    f"{self._resume_next_step}; existing history is preserved. "
                    "Training steps are not offset or changed."
                )
                self._resume_overlap_reported = True
            return
        if step <= self._last_flushed_step:
            raise ValueError(f"Cannot append W&B metrics at already committed global_step={step}")
        row = self._pending_metrics.setdefault(step, {})
        for key, value in metrics.items():
            if isinstance(value, list) and isinstance(row.get(key), list):
                row[key].extend(value)
            else:
                row[key] = list(value) if isinstance(value, list) else value
        self._latest_step = max(self._latest_step, step)
        self._flush_before(self._latest_step - 1)

    def _flush_before(self, before_step: int) -> None:
        for step in sorted(s for s in self._pending_metrics if s < before_step):
            row = self._pending_metrics[step]
            payload = {
                f"{self._prefix}{self.LOGGER_JOIN_CHAR}{key}" if self._prefix else key: (
                    self._concat_images(value, step)
                    if isinstance(value, list)
                    and value
                    and all(isinstance(v, wandb.Image) for v in value)
                    else value
                )
                for key, value in row.items()
            }
            payload["trainer/global_step"] = step
            self.experiment.log(payload, step=step, commit=True)
            del self._pending_metrics[step]
            self._last_flushed_step = step

    @staticmethod
    def _concat_images(images: list[wandb.Image], step: int) -> wandb.Image:
        """Serialize a single image-file, so navigation follows history steps."""
        captions = [
            caption or "" for caption in (wandb.Image.all_captions(images) or [""] * len(images))
        ]
        tiles = [image.image.convert("RGB") for image in images]
        width = max(360, max(tile.width for tile in tiles))
        header_height, gap = 28, 8
        height = header_height + sum(tile.height + header_height + gap for tile in tiles)
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=16)
        draw.text((4, 4), f"global_step={step}", fill="black", font=font)
        y = header_height
        for tile, caption in zip(tiles, captions):
            draw.text((4, y + 4), caption or "", fill="black", font=font)
            canvas.paste(tile, (0, y + header_height))
            y += header_height + tile.height + gap
        return wandb.Image(canvas, caption=f"global_step={step} | " + " ; ".join(captions))

    @rank_zero_only
    def finalize(self, status: str) -> None:
        self._flush_before(self._latest_step + 1)
        super().finalize(status)
