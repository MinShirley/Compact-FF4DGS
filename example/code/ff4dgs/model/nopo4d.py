"""NoPo4D: pose-free feed-forward 4D Gaussian Splatting from multi-view video."""

import huggingface_hub
import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from typing import Any

from ff4dgs.model.decoder.config import Decoder4DGSCfg
from ff4dgs.model.decoder.decoder_4dgs import Decoder4DGS
from ff4dgs.model.decoder.types import DecoderOutput
from ff4dgs.model.backbone import get_backbone
from ff4dgs.model.encoder.encoder import EncoderNoPo4D, EncoderNoPo4DCfg
from ff4dgs.model.encoder.types import EncoderOutput
from ff4dgs.model.types import Gaussians


class NoPo4D(nn.Module, huggingface_hub.PyTorchModelHubMixin):
    """No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians
    from Unposed Multi-View Videos.

    Encodes multi-view videos into 4D Gaussians via EncoderNoPo4D,
    then renders target views with the CUDA splatting decoder.
    """

    def __init__(self, encoder_cfg: EncoderNoPo4DCfg | dict[str, Any], decoder_cfg: Decoder4DGSCfg | dict[str, Any]) -> None:
        super().__init__()
        if isinstance(encoder_cfg, dict):
            encoder_cfg = EncoderNoPo4DCfg.from_dict(encoder_cfg)
        if isinstance(decoder_cfg, dict):
            decoder_cfg = Decoder4DGSCfg(**decoder_cfg)
        backbone = get_backbone(encoder_cfg.backbone)
        self.encoder = EncoderNoPo4D(encoder_cfg, backbone)
        self.decoder = Decoder4DGS(decoder_cfg)
        self.intra_gs_select_cfg = None
        self.intra_gs_select_step = None

    def configure_intra_gs_selection(self, cfg, step=None):
        from ff4dgs.model.intra_gs_select import validate_selection_config
        validate_selection_config(cfg)
        self.intra_gs_select_cfg = cfg
        self.intra_gs_select_step = step

    def select_intra_gaussians(self, output, images, timestamps, num_cameras=1, num_chunks=1, inter_memory=None):
        """GS selection (train.temporal_bank_gs_select): intra-chunk leave-one-time-out selection and
        the chronological temporal bank (ff4dgs/model/temporal_bank_select.py). `inter_memory`
        (streaming) carries the detached bank across calls. No-op when selection is off."""
        cfg = self.intra_gs_select_cfg
        if cfg is not None and getattr(cfg, "temporal_bank_gs_select", False):
            from ff4dgs.model.temporal_bank_select import prune_expired, select_temporal_bank
            events = None
            if inter_memory is not None and (getattr(cfg, "temporal_bank_truncate", False)
                                             or getattr(cfg, "temporal_bank_shorten", False)) and output.gaussians is not None:
                # Streaming ids: map bank truncations back to the chunks stored by the caller.
                from dataclasses import replace as _replace
                start = getattr(inter_memory, "gs_id_counter", 0)
                n = output.gaussians.means.shape[1]
                ids = torch.arange(start, start + n, device=output.gaussians.means.device, dtype=torch.float64)
                output = _replace(output, gaussians=_replace(output.gaussians, gs_id=ids[None].expand(
                    output.gaussians.means.shape[0], -1).clone()))
                inter_memory.gs_id_counter = start + n
                if not hasattr(inter_memory, "truncations"):
                    inter_memory.truncations = []
                events = inter_memory.truncations
            result, bank = select_temporal_bank(
                output, images=images, timestamps=timestamps, num_cameras=num_cameras,
                num_chunks=num_chunks, stride=self.encoder.gaussian_head.stride,
                decoder=self.decoder, cfg=cfg, step=self.intra_gs_select_step,
                history=None if inter_memory is None else inter_memory.temporal_bank,
                truncation_events=events)
            if inter_memory is not None and bank is not None:
                inter_memory.temporal_bank = prune_expired(bank, timestamps.max(), self.decoder)
            return result
        return output

    def forward(self, images: Float[Tensor, "batch cam_time 3 height width"], **kwargs: Any) -> EncoderOutput:
        """Encode camera-major multi-view video (all frames of camera 0, then camera 1, ...) into
        Gaussians and predicted camera poses; see EncoderNoPo4D.forward for the arguments."""
        output = self.encoder(images, **kwargs)
        return self.select_intra_gaussians(output, images, kwargs.get("timestamps"),
                                          kwargs.get("num_cameras", 1), kwargs.get("num_chunks", 1))

    def render(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch num_views 4 4"],
        intrinsics: Float[Tensor, "batch num_views 3 3"],
        image_shape: tuple[int, int],
        timestamps: Float[Tensor, "batch num_views"] | None = None,
    ) -> DecoderOutput:
        """Render target views from Gaussians and camera parameters.

        Args:
            gaussians:    Gaussian primitives produced by the encoder.
            extrinsics:   w2c matrices, shape (B, V, 4, 4).
            intrinsics:   Normalised camera intrinsics, shape (B, V, 3, 3).
            image_shape:  Output resolution as (H, W).
            timestamps:   Global per-view times (B, V); chunk-local Gaussians map them themselves.

        Returns:
            DecoderOutput
        """
        return self.decoder(
            gaussians=gaussians,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            image_shape=image_shape,
            ts=timestamps,
        )
