"""Encoder I/O types: scene input, pose/depth/flow dicts, output dataclass, and abstract Encoder."""

from abc import ABC, abstractmethod
from typing import Generic, NotRequired, TypedDict, TypeVar

import torch.nn as nn
from dataclasses import dataclass
from jaxtyping import Float
from torch import Tensor

from ff4dgs.model.types import Gaussians


# Internal token / pose type alias

# 9-D per-view camera encoding produced by the camera head.
# Layout: [tx, ty, tz | qx, qy, qz, qw | fov_h, fov_w]
#   tx / ty / tz       — w2c translation
#   qx / qy / qz / qw  — rotation quaternion
#   fov_h / fov_w      — vertical and horizontal field of view in radians
PoseEncoding = Float[Tensor, "batch view 9"]


@dataclass(frozen=True)
class SceneInput:
    """Input context for the encoder: groups per-scene data passed in from outside."""
    image:            Float[Tensor, "batch view 3 height width"]
    num_cameras:      int
    timestamps:       Float[Tensor, "batch view"] | None = None
    # Optional known cameras (c2w, pixel intrinsics). They only condition the backbone camera
    # encoder; outputs, Gaussians and rendering use the predicted cameras (DA3 design).
    input_extrinsics: Float[Tensor, "batch view 4 4"] | None = None  # c2w
    input_intrinsics: Float[Tensor, "batch view 3 3"] | None = None  # pixel-space
    temporal_frame: Float[Tensor, "batch view"] | None = None  # frame offsets from sequence anchor


# Typed output dicts used in EncoderOutput

class CameraPoseDict(TypedDict):
    extrinsic_c2w: Float[Tensor, "batch view 4 4"]  # c2w
    extrinsic_w2c: Float[Tensor, "batch view 4 4"]  # w2c
    intrinsic:     Float[Tensor, "batch view 3 3"]  # pixel-space
    encodings:     list[PoseEncoding] | None        # iterative 9-D pose encodings from camera head


class DepthDict(TypedDict):
    depth: Float[Tensor, "batch view height width 1"]          # raw depth values
    depth_conf: Float[Tensor, "batch view height width"]       # raw confidence scores


class OpticalFlowDict(TypedDict):
    # Per-pixel 2D flow predicted by the motion encoder (u, v offsets in pixel space).
    motion_flow_fwd: Float[Tensor, "batch view height width 2"] | None  # frame t to t+1
    motion_flow_bwd: Float[Tensor, "batch view height width 2"] | None  # frame t to t-1

    # Per-pixel confidence of the motion prediction (range [0, 1]).
    motion_prob_fwd: Float[Tensor, "batch view height width"] | None    # confidence for fwd flow
    motion_prob_bwd: Float[Tensor, "batch view height width"] | None    # confidence for bwd flow

    # Relative depth change dZ / Z per context interval (static depth term of the flow loss).
    motion_dz_fwd: NotRequired[Float[Tensor, "batch view height width"] | None]
    motion_dz_bwd: NotRequired[Float[Tensor, "batch view height width"] | None]


@dataclass
class EncoderOutput:
    camera_pose:  CameraPoseDict
    depth:        DepthDict
    gaussians:    Gaussians | None = None
    optical_flow: OpticalFlowDict | None = None
    # Gaussians per time chunk, in concatenation order (None: one chunk). Rendering uses it to
    # draw each view only with its own chunk's Gaussians.
    gaussian_chunk_counts: list[int] | None = None
    # Camera loss only (forward(return_camera_raw=True)): each context view's own per-frame
    # camera-head prediction {"extrinsic_c2w" [B, V, 4, 4], "intrinsic" [B, V, 3, 3] pixels}, in
    # view order, for every chunk, with all gradients (K not detached). Never used for rendering.
    camera_raw: dict[str, Tensor] | None = None
    intra_gs_selection_stats: list[dict] | None = None
    # Training only: every candidate before GS selection (live tensors; None without selection).
    dense_gaussians: Gaussians | None = None
    # GS selection keep masks over the dense candidates: [chunk][sample] bool [count] (no grad).
    gs_selection_masks: list[list[Tensor]] | None = None
    # Detached, pre-selection lifespan scalar ratios for each encoded chunk (opt-in modes).
    lifespan_stats: list[dict[str, Tensor]] | None = None
    # Per chunk (lifespan_mode=log): [N] per-pair distance of ln(r/d) outside [ln min, ln K] (loss.lifespan_prior barrier).
    lifespan_excess: list[Tensor] | None = None


# Abstract encoder base class

T = TypeVar("T")

class Encoder(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        images: Float[Tensor, "batch view 3 height width"],
    ) -> EncoderOutput:
        raise NotImplementedError()
