from typing import TypedDict

from jaxtyping import Bool, Float
from torch import Tensor

from ff4dgs.model.encoder.types import PoseEncoding


class DistillationGeometryOutput(TypedDict):
    """Output from distillation geometry forward pass."""

    pred_pose_enc_list: list[PoseEncoding]
    depth_map: Float[Tensor, "batch view height width"]
    conf_mask: Bool[Tensor, "batch view height width"]
    extrinsic_c2w: Float[Tensor, "batch view 4 4"]  # per view, teacher gauge
    intrinsic: Float[Tensor, "batch view 3 3"]      # pixels of the input image


DistillationOutput = DistillationGeometryOutput
