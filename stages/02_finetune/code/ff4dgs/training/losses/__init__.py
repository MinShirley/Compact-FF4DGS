from torch import nn
from ff4dgs.training.losses.base import Loss
from ff4dgs.training.losses.lpips import LossLpips, LossLpipsCfgWrapper
from ff4dgs.training.losses.mse import LossMse, LossMseCfgWrapper
from ff4dgs.training.losses.opacity import LossOpacity, LossOpacityCfgWrapper
from ff4dgs.training.losses.depth_consis import LossDepthConsis, LossDepthConsisCfgWrapper
from ff4dgs.training.losses.ssim import LossSsim, LossSsimCfgWrapper
from ff4dgs.training.losses.optical_flow import LossOpticalFlow, LossOpticalFlowCfgWrapper
from ff4dgs.training.losses.distill import DistillLoss, LossDistillCfgWrapper
from ff4dgs.training.losses.camera import LossCamera, LossCameraCfgWrapper
from ff4dgs.training.losses.sparse_velocity import LossSparseVelocity, LossSparseVelocityCfgWrapper
from ff4dgs.training.losses.lifespan_prior import LossLifespanPrior, LossLifespanPriorCfgWrapper
LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossOpacityCfgWrapper: LossOpacity,
    LossDepthConsisCfgWrapper: LossDepthConsis,
    LossSsimCfgWrapper: LossSsim,
    LossOpticalFlowCfgWrapper: LossOpticalFlow,
    LossDistillCfgWrapper: DistillLoss,
    LossCameraCfgWrapper: LossCamera,
    LossSparseVelocityCfgWrapper: LossSparseVelocity,
    LossLifespanPriorCfgWrapper: LossLifespanPrior,
}

LossCfgWrapper = (
    LossLpipsCfgWrapper
    | LossMseCfgWrapper
    | LossOpacityCfgWrapper
    | LossDepthConsisCfgWrapper
    | LossSsimCfgWrapper
    | LossOpticalFlowCfgWrapper
    | LossDistillCfgWrapper
    | LossCameraCfgWrapper
    | LossSparseVelocityCfgWrapper
    | LossLifespanPriorCfgWrapper
)

def get_losses(cfgs: list[LossCfgWrapper]) -> list[nn.Module]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
