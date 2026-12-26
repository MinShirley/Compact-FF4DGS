"""Distillation utilities for encoder."""

from jaxtyping import Float
from torch import Tensor

from ff4dgs.training.distillation.types import DistillationGeometryOutput
from ff4dgs.training.distillation.distillation_geometry import DistillationGeometry


class DistillationManager:
    """Manages knowledge distillation operations."""

    distillation_geometry: DistillationGeometry

    def __init__(self, cfg) -> None:
        self.distillation_geometry = DistillationGeometry.create(
            intermediate_layer_idx=cfg.backbone.intermediate_layer_idx,
            ref_view_strategy=getattr(cfg.backbone, "ref_view_strategy", "saddle_balanced"),
        )

    def run(
        self,
        image: Float[Tensor, "batch view 3 height width"],
        num_cameras: int,
        extrinsics: Float[Tensor, "batch view 4 4"] | None = None,
        intrinsics: Float[Tensor, "batch view 3 3"] | None = None,
        unit_views: list[int] | None = None,
    ) -> DistillationGeometryOutput:
        """Run geometry distillation and return outputs."""
        return self.distillation_geometry.run(
            image=image,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            num_cameras=num_cameras,
            unit_views=unit_views,
        )
