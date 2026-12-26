"""Gaussian parameter heads.

GaussianAdapter: activates raw network outputs into a Gaussians dataclass.
GaussianHead: predicts appearance parameters (NoPo4D DPT head, or the FineSplat-style
    appearance tower), places Gaussians on the depth point map, optionally on a
    subsampled pixel grid, injects motion encoder velocity and assembles the Gaussians.
"""
import math
from dataclasses import dataclass, replace
from typing import ClassVar, Literal

import torch
import torch.nn as nn
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor

from ff4dgs.model.heads.appearance.appearance_tower import AppearanceKVCache, AppearanceTower, AppearanceTowerCfg
from ff4dgs.model.types import Gaussians
from ff4dgs.geometry.camera import batchify_unproject_depth_map_to_point_map, normalize_intrinsics
from ff4dgs.utils.misc import scaled_sigmoid
from ff4dgs.utils.temporal import dt_to_cov_t
from ff4dgs.utils.lifespan import log_offset_radius, motion_limited_radius, opacity_limited_radius

from ff4dgs.model.encoder.types import CameraPoseDict, DepthDict, SceneInput


@dataclass
class GaussianHeadCfg:
    dim_in: int = 2048
    patch_size: int = 14
    feature_dim: int = 256
    # FineSplat stage-1 appearance tower. It fixes the Gaussian stride (one Gaussian per
    # stride x stride pixel cell; position and velocity are read at one pixel of the cell).
    appearance_tower: AppearanceTowerCfg = None
    # Colour SH DC = the input RGB of the Gaussian's pixel (InfiniSplat v2 style) + the tower's
    # prediction, which therefore starts as a delta of 0 (the new output layer starts near zero;
    # with parameterization "finesplat" the pretrained colour rows are zeroed at construction).
    rgb_residual: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.appearance_tower, dict):
            self.appearance_tower = AppearanceTowerCfg(**self.appearance_tower)


@dataclass
class GaussianAdapterCfg:
    """Configuration for the Gaussian adapter."""
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int
    is_4d: bool
    max_dxyz: float
    min_dxyz: float
    dxyz_bias: float
    use_opacity_sh: bool = False
    # "gc4d" (default for saved configs without the key): new output layer; scales bounded by
    #   gaussian_scale_min/max relative to depth, focal length and stride; higher SH bands attenuated.
    # "finesplat": FineSplat stage-1's own pretrained head and activations (gaussian_scale_min/max
    #   unused): world scale = exp(min(raw + finesplat_scale_bias, finesplat_scale_max)),
    #   opacity = sigmoid(SH_C0 * (raw + finesplat_opacity_bias)), SH unattenuated. The bias/max
    #   values are FineSplat's configs/DL3DV/train/stage1/stage1.yaml for stage1_224res.pt.
    parameterization: Literal["gc4d", "finesplat"] = "gc4d"
    finesplat_scale_bias: float = -5.5137
    finesplat_scale_max: float = -1.2
    finesplat_opacity_bias: float = 4.0
    # FineSplat scale unit. "absolute" (default for saved configs without the key): the world
    #   scale above. "depth": s = stopgrad(d) / f * exp(min(raw + finesplat_depth_scale_offset,
    #   log(finesplat_depth_scale_max_px))), i.e. exp(...) is the size in pixels; d = the
    #   Gaussian's own (subsampled) depth, detached (depth learns only through the means);
    #   f = mean(fx, fy) of the view's pixel K, gradient-free (fixed-K policy).
    finesplat_scale_mode: Literal["absolute", "depth"] = "absolute"
    # Median pretrained raw scale is 0.64 on N3DV cook_spinach at 224x288, so -0.64 starts at a
    # median of ~1 px there; config/model/encoder/nopo4d.yaml sets the offset for its resolution.
    finesplat_depth_scale_offset: float = -0.64
    finesplat_depth_scale_max_px: float = 6.0   # NoPo4D range 0.1-3 x stride 2 = 0.2-6 px
    # Opt-in radius cap in units of the GS's max world scale; zero preserves legacy exactly.
    lifespan_motion_tol: float = 0.0
    # Opt-in opacity coupling: radius soft-capped at lifespan_opacity_length * opacity**gamma (chunk-local
    # time = chunk lengths; opacity detached). 0 disables it and preserves legacy exactly.
    lifespan_opacity_length: float = 0.0
    lifespan_opacity_gamma: float = 1.0
    # harmonic: soft-min caps above (saturate: d ln r_out / d ln r = 1/(1 + r/R)); log_offset:
    # r * opacity**gamma / (1 + interval*speed/(tol*max scale)), detached factors, slope 1 always.
    # log_offset ignores lifespan_opacity_length and needs motion_encoder.lifespan_mode=log.
    lifespan_cap_mode: Literal["harmonic", "log_offset"] = "harmonic"


class GaussianAdapter(nn.Module):
    """Convert raw network outputs into a Gaussians dataclass."""

    cfg: GaussianAdapterCfg
    sh_mask: Tensor
    opacity_sh_mask: Tensor
    VEL_PARAMS_SPLIT: ClassVar[list[int]] = [1, 3, 3, 3, 3]

    @staticmethod
    def get_no_vel_split(sh_degree: int) -> list[int]:
        """Channel split for non-velocity params: scale, rotation, harmonics, dxyz, opacity_sh."""
        d_sh = (sh_degree + 1) ** 2
        return [3, 4, 3 * d_sh, 3, d_sh]

    def __init__(self, cfg: GaussianAdapterCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.lifespan_stats = None
        if not math.isfinite(cfg.lifespan_motion_tol) or cfg.lifespan_motion_tol < 0:
            raise ValueError("lifespan_motion_tol must be finite and nonnegative")
        if not math.isfinite(cfg.lifespan_opacity_length) or cfg.lifespan_opacity_length < 0:
            raise ValueError("lifespan_opacity_length must be finite and nonnegative")
        if not math.isfinite(cfg.lifespan_opacity_gamma) or cfg.lifespan_opacity_gamma < 0 or (
                cfg.lifespan_opacity_gamma == 0 and cfg.lifespan_cap_mode != "log_offset"):
            raise ValueError("lifespan_opacity_gamma must be finite and positive (0 = off only in log_offset)")
        if cfg.parameterization not in ("gc4d", "finesplat"):
            raise ValueError(f"unknown Gaussian parameterization {cfg.parameterization!r}")
        if cfg.finesplat_scale_mode not in ("absolute", "depth"):
            raise ValueError(f"unknown finesplat_scale_mode {cfg.finesplat_scale_mode!r}")
        if cfg.finesplat_depth_scale_max_px <= 0:
            raise ValueError("finesplat_depth_scale_max_px must be positive")

        # SH masks: DC-biased init, higher-degree bands attenuated (not for FineSplat's pretrained SH)
        self.register_buffer("sh_mask", torch.ones(self.d_sh, dtype=torch.float32), persistent=False)
        if cfg.parameterization == "gc4d":
            for deg in range(1, cfg.sh_degree + 1):
                self.sh_mask[deg**2 : (deg + 1)**2] = 0.1 * 0.25 ** deg

        self.register_buffer("opacity_sh_mask", torch.zeros(self.d_sh, dtype=torch.float32), persistent=False)
        self.opacity_sh_mask[0] = 0.1
        for deg in range(1, cfg.sh_degree + 1):
            self.opacity_sh_mask[deg**2 : (deg + 1)**2] = 0.1 * 0.25 ** deg

        vel_split = GaussianAdapter.VEL_PARAMS_SPLIT if cfg.is_4d else []
        self.gs_params_split = GaussianAdapter.get_no_vel_split(cfg.sh_degree) + vel_split

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        """Total input dim including velocity channels."""
        return sum(self.gs_params_split)

    @property
    def d_in_no_vel(self) -> int:
        """Input dim without velocity: opacity + gaussian params + confidence."""
        return 1 + sum(GaussianAdapter.get_no_vel_split(self.cfg.sh_degree)) + 1

    def forward(
        self,
        means: Float[Tensor, "batch gaussian 3"],
        raw_gaussians: Float[Tensor, "batch gaussian _"],
        eps: float = 1e-8,
        ts: Float[Tensor, "batch view h w"] | None = None,
        lifespan_interval: Float[Tensor, "batch gaussian"] | None = None,
        lifespan_fwd: Float[Tensor, "batch gaussian"] | None = None,
    ) -> Gaussians:
        """Activate raw Gaussian parameters and assemble a Gaussians dataclass.

        Args:
            means:         3D Gaussian centers in world space.
            raw_gaussians: Flat parameter vector (opacity, scale, rotation, SH, dxyz,
                           opacity_sh, and optionally cov_t, ms3_fwd/bwd, omega_fwd/bwd).
            eps:           Small epsilon added to rotation norm for numerical stability.
            ts:            Per-Gaussian timestamps; None for static (3D) scenes.

        Returns:
            Gaussians dataclass with all attributes activated and assembled.
        """
        # Split into opacity and per-attribute groups
        self.lifespan_stats = None
        opacities = raw_gaussians[..., 0].sigmoid()
        params = raw_gaussians[..., 1:].split(self.gs_params_split, dim=-1)
        scales, rotations, sh, dxyz, opacity_sh = params[:5]

        # 4D temporal parameters (None in static mode)
        if self.cfg.is_4d:
            cov_t, ms3_fwd, ms3_bwd, omega_fwd, omega_bwd = params[5:]
            cov_t = cov_t.squeeze(-1)
        else:
            cov_t = ms3_fwd = ms3_bwd = omega_fwd = omega_bwd = None

        # Position residual
        if dxyz is not None:
            dxyz = scaled_sigmoid(dxyz, self.cfg.dxyz_bias, self.cfg.min_dxyz, self.cfg.max_dxyz)
            means = means + dxyz

        # Temporal covariance activation
        cov_t_fwd = None
        if cov_t is not None and self.cfg.lifespan_cap_mode == "log_offset":
            if lifespan_interval is None:
                raise RuntimeError("lifespan_cap_mode=log_offset needs motion_encoder.lifespan_mode=log")
            cov_t, self.lifespan_stats = log_offset_radius(
                cov_t, lifespan_interval, opacities, self.cfg.lifespan_opacity_gamma,
                scales, ms3_fwd, ms3_bwd, self.cfg.lifespan_motion_tol)
            cov_t = dt_to_cov_t(cov_t)
            if lifespan_fwd is not None:
                cov_t_fwd = dt_to_cov_t(log_offset_radius(
                    lifespan_fwd, lifespan_interval, opacities, self.cfg.lifespan_opacity_gamma,
                    scales, ms3_fwd, ms3_bwd, self.cfg.lifespan_motion_tol)[0])
        elif cov_t is not None:
            if lifespan_fwd is not None:
                raise RuntimeError("Split lifespans need lifespan_cap_mode=log_offset")
            if self.cfg.lifespan_motion_tol > 0:
                cov_t, self.lifespan_stats = motion_limited_radius(
                    cov_t, scales, ms3_fwd, ms3_bwd, self.cfg.lifespan_motion_tol)
            if self.cfg.lifespan_opacity_length > 0:
                cov_t, opacity_stats = opacity_limited_radius(
                    cov_t, opacities, self.cfg.lifespan_opacity_length, self.cfg.lifespan_opacity_gamma)
                self.lifespan_stats = {**(self.lifespan_stats or {}), **opacity_stats}
            cov_t = dt_to_cov_t(cov_t)

        # Normalize rotations and apply SH masks
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3) * self.sh_mask

        return Gaussians(
            means=means.float(),
            harmonics=sh.float(),
            opacities=opacities.float(),
            opacity_sh=(opacity_sh * self.opacity_sh_mask).float() if self.cfg.use_opacity_sh else None,
            scales=scales.float(),
            rotations=rotations.float(),
            t=ts,
            ms3_fwd=ms3_fwd,
            ms3_bwd=ms3_bwd,
            omega_fwd=omega_fwd,
            omega_bwd=omega_bwd,
            cov_t=cov_t,
            cov_t_fwd=cov_t_fwd,
        )

    def rescale_scales(
        self,
        raw_scales: Float[Tensor, "batch view 3 height width"],
        depth_map: Float[Tensor, "batch view height width"],
        intrinsics: Float[Tensor, "batch view 3 3"],
    ) -> Float[Tensor, "batch view 3 height width"]:
        """Activate raw scale channels and convert to metric world-space values."""
        _, _, h, w = depth_map.shape
        pixel_size = 1 / torch.tensor((w, h), dtype=raw_scales.dtype, device=raw_scales.device)
        intr_inv   = normalize_intrinsics(intrinsics, w, h)[..., :2, :2].inverse()
        multiplier = (0.1 * einsum(intr_inv, pixel_size, "... i j, j -> ... i")).sum(dim=-1)

        scale_min, scale_max = self.cfg.gaussian_scale_min, self.cfg.gaussian_scale_max
        return (
            (scale_min + (scale_max - scale_min) * raw_scales.sigmoid())
            * rearrange(depth_map,  "b v h w -> b v 1 h w")
            * rearrange(multiplier, "b v -> b v 1 1 1")
        )


SH_C0 = 0.28209479177387814  # colour = SH_C0 * DC + 0.5 (degree-0 SH, gsplat convention)


class GaussianHead(nn.Module):
    """Predict Gaussian parameters and place them on the (optionally subsampled) depth point map."""

    def __init__(self, cfg: GaussianHeadCfg, head_out_dim: int, gaussian_adapter: GaussianAdapter,
                 image_mean=(0.485, 0.456, 0.406), image_std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.cfg = cfg
        self.gaussian_adapter = gaussian_adapter
        # SceneInput.image is backbone-normalized; FineSplat's RGB ray channels require [0,1].
        self.register_buffer("image_mean", torch.tensor(image_mean).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(image_std).view(1, 1, 3, 1, 1), persistent=False)

        if cfg.appearance_tower is None:
            raise ValueError("gaussian_head.appearance_tower is required")
        # The tower predicts opacity, scale, rotation and colour SH. The remaining static
        # channels (position residual, opacity SH, confidence) are left at zero.
        self.tower_out_dim = 1 + 3 + 4 + 3 * gaussian_adapter.d_sh
        self.tower_pad_dim = head_out_dim - self.tower_out_dim
        self.finesplat = gaussian_adapter.cfg.parameterization == "finesplat"
        if self.finesplat:
            # FineSplat's own head [depth 1 | image_offset 2 | SH | scale 3 | rot 4 | opacity 1]
            # (depth and offset are discarded: positions come from the geometry branch).
            # use_opacity_sh: a separate zero-initialised head adds the view-dependent opacity SH.
            tower_cfg = replace(cfg.appearance_tower, pretrained_output=True,
                                opacity_sh_dim=gaussian_adapter.d_sh if gaussian_adapter.cfg.use_opacity_sh else 0)
            self.appearance_tower = AppearanceTower(tower_cfg, self.tower_out_dim + 3)
            if cfg.rgb_residual:
                # Start colour = input pixel: zero every colour row (SH DC and higher bands) of every
                # sub-Gaussian. Constructor only; a FF4DGS checkpoint loaded afterwards (resume,
                # weights-only start, inference) overwrites these rows with its trained values.
                self.appearance_tower.zero_output_channels(slice(3, 3 + 3 * gaussian_adapter.d_sh))
        else:
            self.appearance_tower = AppearanceTower(cfg.appearance_tower, self.tower_out_dim)
            self.appearance_tower.init_output_bias(self._initial_raw_bias(cfg.appearance_tower))
        self.stride = self.appearance_tower.stride

    def _finesplat_to_ff4dgs(self, raw: Tensor) -> Tensor:
        """FineSplat raw [depth|offset|SH|scale|rot|opacity] (dim 2) -> FF4DGS layout
        [opacity logit | scale 3 | rot 4 | SH], with FineSplat's activations. The scale is the
        world scale ("absolute") or the size in pixels ("depth"; see `finesplat_world_scales`)."""
        a = self.gaussian_adapter.cfg
        _, _, sh, scales, rotations, opacity = raw.split([1, 2, 3 * self.gaussian_adapter.d_sh, 3, 4, 1], dim=2)
        if a.finesplat_scale_mode == "depth":
            scales = (scales + a.finesplat_depth_scale_offset).clamp(
                max=math.log(a.finesplat_depth_scale_max_px)).exp()
        else:
            scales = (scales + a.finesplat_scale_bias).clamp(max=a.finesplat_scale_max).exp()
        # degree-0 opacity SH evaluated (SH_C0 * coefficient); the adapter applies the sigmoid
        opacity = SH_C0 * (opacity + a.finesplat_opacity_bias)
        return torch.cat([opacity, scales, rotations, sh], dim=2)

    def finesplat_world_scales(
        self,
        scales: Float[Tensor, "batch view 3 height width"],
        depth_map: Float[Tensor, "batch view height width"],
        intrinsics: Float[Tensor, "batch view 3 3"],
    ) -> Float[Tensor, "batch view 3 height width"]:
        """FineSplat world scales. "absolute": unchanged. "depth": pixel size x stopgrad(d) / f,
        with d the Gaussian's own (subsampled) depth and f = mean(fx, fy) in pixels of the
        input/render image; neither carries a gradient into the scale."""
        if self.gaussian_adapter.cfg.finesplat_scale_mode != "depth":
            return scales
        focal = 0.5 * (intrinsics[..., 0, 0] + intrinsics[..., 1, 1]).detach()
        return scales * (depth_map.detach() / focal[..., None, None]).unsqueeze(2)

    def _initial_raw_bias(self, tower_cfg: AppearanceTowerCfg) -> Tensor:
        """Raw values giving the configured initial opacity and scale, identity rotation, grey colour."""
        logit = lambda p: torch.log(torch.tensor(p / (1 - p)))
        bias = torch.zeros(self.tower_out_dim)
        bias[0] = logit(tower_cfg.init_opacity)
        bias[1:4] = logit(tower_cfg.init_scale_fraction)
        bias[4] = 1.0  # quaternion (w, x, y, z)
        return bias

    def forward(
        self,
        scene_input: SceneInput,
        camera_pose: CameraPoseDict,
        depth: DepthDict,
        velocity: Float[Tensor, "batch view vel_dim height width"] | None = None,
        appearance_cache: AppearanceKVCache | None = None,
        lifespan_interval: Float[Tensor, "batch view"] | None = None,
        lifespan_fwd: Float[Tensor, "batch view height width"] | None = None,
    ) -> Gaussians:
        """Run the appearance head and return assembled Gaussians.

        Args:
            scene_input:   Input images, timestamps, and camera layout.
            camera_pose:   Extrinsics (w2c) and intrinsics for each view.
            depth:         Depth map from the depth head.
            velocity:      Optional motion encoder output; injected before the confidence channel.
            appearance_cache: Cross-chunk KV cache of the appearance tower (stage-3 PRoPE blocks).

        Returns:
            Gaussians assembled from the predicted and activated parameters.
        """
        h, w = scene_input.image.shape[-2:]
        offset = self.stride // 2
        subsample = lambda x: x[..., offset::self.stride, offset::self.stride]

        depth_map = depth["depth"]
        point_map = batchify_unproject_depth_map_to_point_map(
            depth_map, camera_pose["extrinsic_w2c"], camera_pose["intrinsic"]
        )

        images_rgb = scene_input.image.float() * self.image_std + self.image_mean
        # Heads run outside backbone autocast. Explicitly enable mixed precision for the
        # large appearance transformer, then return to fp32 for Gaussian geometry.
        with torch.autocast(device_type=images_rgb.device.type, dtype=torch.bfloat16,
                            enabled=images_rgb.device.type == "cuda"):
            raw_params = self.appearance_tower(
                images_rgb, camera_pose["extrinsic_c2w"], camera_pose["intrinsic"],
                scene_input.num_cameras, scene_input.temporal_frame, kv_cache=appearance_cache,
            ).float()
        opacity_sh = None
        if self.finesplat:
            if self.appearance_tower.opacity_sh_decoder is not None:
                d_sh = self.gaussian_adapter.d_sh
                raw_params, opacity_sh = raw_params[:, :, :-d_sh], raw_params[:, :, -d_sh:]
            raw_params = self._finesplat_to_ff4dgs(raw_params)
        if self.cfg.rgb_residual:
            # Same pixel of each cell as depth and velocity; SH layout (rgb, d_sh), DC first.
            d_sh = self.gaussian_adapter.d_sh
            dc = 8 + torch.arange(3, device=raw_params.device) * d_sh
            base = (subsample(images_rgb) - 0.5) / SH_C0
            raw_params = raw_params.index_add(2, dc, base.to(raw_params.dtype))
        b, v, _, gh, gw = raw_params.shape
        if opacity_sh is None:
            raw_params = torch.cat([raw_params, raw_params.new_zeros(b, v, self.tower_pad_dim, gh, gw)], dim=2)
        else:   # pad layout [dxyz 3 | opacity SH d_sh | confidence 1]
            raw_params = torch.cat([raw_params, raw_params.new_zeros(b, v, 3, gh, gw), opacity_sh.to(raw_params.dtype),
                                    raw_params.new_zeros(b, v, self.tower_pad_dim - 3 - opacity_sh.shape[2], gh, gw)], dim=2)

        # Positions and velocity are read at the same pixel of each cell.
        depth_map = subsample(depth_map)
        point_map = subsample(point_map.movedim(-1, 2)).movedim(2, -1)

        # Inject velocity between static params and confidence channel
        if velocity is not None:
            raw_params = torch.cat([raw_params[:, :, :-1], subsample(velocity), raw_params[:, :, -1:]], dim=2)

        # FineSplat scales: absolute world sizes, or pixel sizes x stopgrad(depth) / focal (pixels
        # of the full image, no stride factor). ff4dgs: rescale_scales measures in full-image pixels,
        # so the stride converts the unit to one grid cell.
        if self.finesplat:
            world_scales = self.finesplat_world_scales(raw_params[:, :, 1:4], depth_map, camera_pose["intrinsic"])
        else:
            world_scales = self.stride * self.gaussian_adapter.rescale_scales(
                raw_params[:, :, 1:4], depth_map, camera_pose["intrinsic"])
        rescaled_params = torch.cat([raw_params[:, :, :1], world_scales, raw_params[:, :, 4:]], dim=2)

        # Flatten each sampled pixel into its own Gaussian; discard the confidence channel.
        gs_feats, gs_means, gs_times = self._prepare_gaussians(
            rescaled_params[:, :, :-1], point_map, scene_input.timestamps,
        )

        interval = None
        if lifespan_interval is not None:   # per-view context interval -> per Gaussian
            b, v, gh, gw = point_map.shape[:4]
            interval = lifespan_interval.reshape(b, v, 1, 1).expand(b, v, gh, gw).reshape(b, -1)
        radius_fwd = None
        if lifespan_fwd is not None:   # split lifespans: forward radius on the same pixels as velocity
            radius_fwd = subsample(lifespan_fwd).reshape(lifespan_fwd.shape[0], -1)
        return self.gaussian_adapter(means=gs_means, raw_gaussians=gs_feats, ts=gs_times,
                                     lifespan_interval=interval, lifespan_fwd=radius_fwd)

    def _prepare_gaussians(
        self,
        anchor_feats: Float[Tensor, "batch view raw_gs_dim height width"],
        point_map: Float[Tensor, "batch view height width 3"],
        timestamps: Float[Tensor, "batch view"] | None = None,
    ) -> tuple[
        Float[Tensor, "batch num_gaussians raw_gs_dim"],
        Float[Tensor, "batch num_gaussians 3"],
        Float[Tensor, "batch num_gaussians"] | None,
    ]:
        """Flatten sampled pixels into separate Gaussians without fusion.

        Returns times as [batch, num_gaussians] or None when timestamps are absent.
        """
        b, v, h, w, _ = point_map.shape
        num_gs = v * h * w

        feats_out = anchor_feats.permute(0, 1, 3, 4, 2).reshape(b, num_gs, -1)
        pts_out   = point_map.reshape(b, num_gs, 3)
        times_out = None

        # Broadcast per-view timestamps to all pixels, then flatten
        if timestamps is not None:
            times_out = timestamps.view(b, v, 1, 1).expand(b, v, h, w).reshape(b, num_gs)

        return feats_out, pts_out, times_out

