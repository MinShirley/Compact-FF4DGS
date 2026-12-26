"""Distillation package for knowledge distillation operations."""

from ff4dgs.training.distillation.distillation import DistillationManager
from ff4dgs.training.distillation.distillation_base import DistillationBase
from ff4dgs.training.distillation.distillation_geometry import DistillationGeometry
from ff4dgs.training.distillation.types import DistillationGeometryOutput, DistillationOutput

__all__ = [
    "DistillationManager",
    "DistillationBase",
    "DistillationGeometry",
    "DistillationGeometryOutput",
    "DistillationOutput",
]
