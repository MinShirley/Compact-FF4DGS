"""View sampler registry and factory."""

from typing import Any
from torch import Generator

from ff4dgs.utils.step_tracker import StepTracker
from ff4dgs.data.view_samplers.base import ViewSampler
from ff4dgs.data.view_samplers.bounded_video import ViewSamplerBoundedVideo, ViewSamplerBoundedVideoCfg

VIEW_SAMPLERS: dict[str, ViewSampler[Any]] = {
    "bounded_video": ViewSamplerBoundedVideo,
}

ViewSamplerCfg = ViewSamplerBoundedVideoCfg


def get_view_sampler(
    cfg: ViewSamplerCfg,
    step_tracker: StepTracker | None,
    generator: Generator | None = None,
) -> ViewSampler[Any]:
    return VIEW_SAMPLERS[cfg.name](cfg, step_tracker, generator=generator)
