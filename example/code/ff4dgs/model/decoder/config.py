"""Decoder configuration dataclass."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class Decoder4DGSCfg:
    """Configuration for Decoder4DGS."""
    name: Literal["4dgs"]
    background_color: list[float]
    chunk_size: int
    reuse_static_attributes: bool = False
    group_same_timestamps: bool = False
    # gsplat depth channel: "RGB+ED" expected depth (alpha-normalised, default) or "RGB+D"
    # (alpha-weighted sum). RGB is identical; only rendered depth (depth_consis, depth metrics/media) differs.
    render_mode: Literal["RGB+ED", "RGB+D"] = "RGB+ED"
    # Training only: a uniformly random background colour per decoder call (train mode with
    # gradients), so uncovered pixels cannot borrow a fixed background; no_grad renders (GS
    # selection) and evaluation keep background_color.
    random_background: bool = False
    # "forward": ignore the backward velocity/omega and extrapolate past times with the negated
    # forward ones (constant motion); "both" (default) uses each direction's own prediction.
    motion_directions: Literal["both", "forward"] = "both"
    opacity_sh_mode: Literal["logit", "nopo4d"] = "logit"
