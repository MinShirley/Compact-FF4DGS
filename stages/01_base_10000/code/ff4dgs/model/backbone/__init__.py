from typing import Union

from ff4dgs.model.backbone.da3 import BackboneDA3, BackboneDA3Cfg
from ff4dgs.model.backbone.types import Backbone

BACKBONES = {
    "da3": BackboneDA3,
}

BACKBONE_CFGS = {
    "da3": BackboneDA3Cfg,
}

BackboneCfgUnion = Union[BackboneDA3Cfg]


def get_backbone(cfg: BackboneCfgUnion) -> Backbone:
    return BACKBONES[cfg.name](cfg)
