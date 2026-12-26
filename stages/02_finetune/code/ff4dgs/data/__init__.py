"""Dataset registry and factory for constructing dataset instances."""

from dataclasses import fields
from typing import Type
from torch import Generator

from ff4dgs.utils.step_tracker import StepTracker
from ff4dgs.data.types import Stage
from ff4dgs.data.view_samplers import get_view_sampler
from ff4dgs.data.datasets.base import BaseDataset
from ff4dgs.data.datasets.exo4d_otf import DatasetExo4DOTF, DatasetExo4DOTFCfgWrapper

DATASETS: dict[str, Type[BaseDataset]] = {
    "exo4d_otf": DatasetExo4DOTF,  # on-the-fly MP4 decode of raw Ego-Exo4D
}

DatasetCfgWrapper = DatasetExo4DOTFCfgWrapper


def get_dataset(
    cfgs: list[DatasetCfgWrapper],
    stage: Stage,
    step_tracker: StepTracker | None,
    generator: Generator | None = None,
) -> BaseDataset:
    assert len(cfgs) == 1, f"Expected exactly one dataset config, got {len(cfgs)}"
    (cfg_wrapper,) = cfgs
    (field,) = fields(type(cfg_wrapper))
    cfg = getattr(cfg_wrapper, field.name)
    view_sampler = get_view_sampler(cfg.view_sampler, step_tracker, generator=generator)
    return DATASETS[cfg.name](cfg, stage, view_sampler)
