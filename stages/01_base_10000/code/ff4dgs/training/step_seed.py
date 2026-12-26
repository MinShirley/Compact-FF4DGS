"""Re-seed the training process's random streams from (seed, rank, global step) before each step.

With the step-indexed DataSampler this makes a run resumed from a checkpoint draw the same random
numbers (pose-conditioning coin, flow-pair subsampling, ...) as an uninterrupted run, without
storing RNG states in the checkpoint."""

import random

import numpy as np
import torch
from lightning.pytorch import Callback


def step_seed(seed: int, rank: int, step: int) -> int:
    return int(np.random.SeedSequence([seed, rank, step]).generate_state(1)[0])


class StepSeed(Callback):
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        value = step_seed(self.seed, trainer.global_rank, trainer.global_step)
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)  # also seeds every CUDA device
