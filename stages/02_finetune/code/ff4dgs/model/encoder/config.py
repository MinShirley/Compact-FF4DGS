"""EncoderNoPo4DCfg: top-level encoder configuration dataclass."""

from typing import Any, Literal
from dataclasses import dataclass, field

from ff4dgs.model.heads.gaussian import GaussianAdapterCfg, GaussianHeadCfg
from ff4dgs.model.heads.motion import MotionEncoderCfg
from ff4dgs.model.backbone import BackboneCfgUnion, BACKBONE_CFGS


@dataclass
class EncoderNoPo4DCfg:
    # Model identity
    name: Literal["nopo4d"]

    # Backbone config
    backbone: BackboneCfgUnion

    # Sub-module configs
    gaussian_adapter: GaussianAdapterCfg
    gaussian_head: GaussianHeadCfg = field(default_factory=GaussianHeadCfg)
    motion_encoder: MotionEncoderCfg = field(default_factory=MotionEncoderCfg)
    # First DA3 block of the separate motion branch (blocks motion_split_start-23, no cross-chunk
    # cache, NoPo4D time token on chunk-local time). 8 = directly after the frozen blocks 0-7 and
    # DA3-Large's alt_start, so no trainable block is shared with geometry.
    motion_split_start: int = 8
    # Where the motion head reads its DA3 tokens. "split": the separate motion blocks above
    # (NoPo4D blocks, own time token, no cross-chunk cache). "shared": the geometry tokens
    # themselves (no motion blocks; motion then also sees the geometry KV cache). "tied": the
    # geometry blocks motion_split_start-23 run a second time, without the cross-chunk cache, on
    # this chunk only (split's forward with the geometry weights: no extra parameters).
    motion_feature_source: Literal["split", "shared", "tied"] = "split"
    # tied only. true: the motion pass's gradients also train the shared geometry blocks.
    # false: the motion pass uses detached weights (the blocks learn from geometry only, as split).
    motion_tied_weight_grad: bool = True
    # true: the anchor chunk runs unconditioned once; its camera-head pose encodings averaged per
    # camera over the anchor's frames give one rig (c2w, K), used, with gradients, as the actual
    # camera of every chunk (heads, rendering); later chunks skip the camera head. false: each
    # chunk uses each camera's first-frame prediction of that chunk (older checkpoints).
    fixed_anchor_pose: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EncoderNoPo4DCfg":
        """Convert a plain dict to EncoderNoPo4DCfg."""
        d = dict(d)
        backbone_d = d.pop("backbone")
        if isinstance(backbone_d, dict):
            backbone_cls = BACKBONE_CFGS[backbone_d["name"]]
            backbone_d = backbone_cls(**backbone_d)
        d["backbone"] = backbone_d
        for key, cls_ in (
            ("gaussian_adapter", GaussianAdapterCfg),
            ("gaussian_head", GaussianHeadCfg),
            ("motion_encoder", MotionEncoderCfg),
        ):
            if key in d and isinstance(d[key], dict):
                d[key] = cls_(**d[key])
        return cls(**d)
