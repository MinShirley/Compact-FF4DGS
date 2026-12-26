
"""
CUDA-backed Gaussian splatting decoder.
Wraps gsplat.rasterization to render Gaussian splats into RGB + expected depth ("RGB+ED": the
alpha-weighted depth divided by alpha, so depth is not darkened at low coverage; 0 where alpha = 0).

Supports both 3D and 4D Gaussians:
- 3D: Standard Gaussian splatting with static Gaussians
- 4D: Temporal Gaussians with motion model, allowing dynamic scenes to be rendered at arbitrary timestamps
"""

from dataclasses import replace
from math import sqrt

import torch
import torch.nn.functional as F
from torch import Tensor
from jaxtyping import Float
from gsplat import rasterization, spherical_harmonics

from ff4dgs.model.types import Gaussians
from ff4dgs.model.decoder.config import Decoder4DGSCfg
from ff4dgs.model.decoder.types import Decoder, DecoderOutput

DEFAULT_NEAR_PLANE = 0.001
DEFAULT_RADIUS_CLIP = 0.1


class Decoder4DGS(Decoder[Decoder4DGSCfg]):
    """CUDA-accelerated splatting decoder for Gaussian rendering."""
    background_color: Float[Tensor, "3"]

    def __init__(self, cfg: Decoder4DGSCfg) -> None:
        super().__init__(cfg)
        self.chunk_size = cfg.chunk_size
        self.register_buffer(
            "background_color",
            torch.tensor(cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def _apply_opacity_sh(
        self,
        op_chunk: Float[Tensor, "views gaussian"],
        xyz_chunk: Float[Tensor, "views gaussian 3"],
        opacity_sh: Float[Tensor, "gaussian d_sh"],
        chunk_viewmats: Float[Tensor, "views 4 4"],
        sh_degree: int,
        num_views: int,
        marginal: Float[Tensor, "views gaussian"] | None = None,
    ) -> Float[Tensor, "views gaussian"]:
        """NoPo4D uses clamp(base * marginal + SH). The legacy MVP form is sigmoid(logit(base) + SH(view)) [x marginal].

        op_chunk is the base (time-independent) opacity when `marginal` is given. The SH term is
        added in logit space (no clamp, so gradients never vanish; zero coefficients give back the
        base opacity). Uses the fused single-channel kernel of third_party/mvp/sh_cuda (mvp_cuda,
        which returns sigmoid of the SH sum) when installed, else gsplat's SH plus a sigmoid."""
        R = chunk_viewmats[:, :3, :3]
        t_vec = chunk_viewmats[:, :3, 3:]
        cam_pos = -(R.mT @ t_vec).squeeze(-1)                          # (views, 3)
        dirs = F.normalize(xyz_chunk - cam_pos.unsqueeze(1), dim=-1)   # (views, G, 3)
        if opacity_sh.dim() == 3:                                       # decoder passes (G, d_sh, 1)
            opacity_sh = opacity_sh[..., 0]
        coeffs = opacity_sh.float().unsqueeze(0).expand(num_views, -1, -1)  # (views, G, d_sh)
        if self.cfg.opacity_sh_mode == "nopo4d":
            sh_val = spherical_harmonics(sh_degree, dirs, coeffs.unsqueeze(-1).expand(-1, -1, -1, 3))[..., 0]
            opacity = op_chunk if marginal is None else op_chunk * marginal
            return (opacity + sh_val).clamp(0, 1)
        logit_base = torch.logit(op_chunk.float().clamp(1e-6, 1 - 1e-6))
        try:
            from mvp_cuda import spherical_harmonics_opacity
        except ImportError:
            spherical_harmonics_opacity = None
        if spherical_harmonics_opacity is not None and dirs.is_cuda:
            # Fold logit(base) into the DC coefficient (DC basis constant 0.28209479).
            dc = coeffs[..., :1] + logit_base.unsqueeze(-1) / 0.28209479177387814
            coeffs = torch.cat([dc, coeffs[..., 1:]], dim=-1)
            opacity = spherical_harmonics_opacity(sh_degree, dirs, coeffs.unsqueeze(-1))[..., 0]
        else:
            sh_val = spherical_harmonics(sh_degree, dirs, coeffs.unsqueeze(-1).expand(-1, -1, -1, 3))[..., 0]
            opacity = torch.sigmoid(logit_base + sh_val)
        # The view term acts before the temporal decay: an expired Gaussian (marginal 0) stays
        # invisible from every direction.
        return opacity if marginal is None else opacity * marginal

    @staticmethod
    def _rasterize_scene(*, means, rotations, scales, opacities, colors, viewmats, intrinsics,
                         background, image_shape, sh_degree, render_mode="RGB+ED"):
        """Use one gsplat contract for both per-view and shared-scene rendering."""
        height, width = image_shape
        rendering, alpha, _ = rasterization(
            means=means.float(), quats=rotations.float(), scales=scales,
            opacities=opacities.float(), colors=colors, viewmats=viewmats, Ks=intrinsics,
            width=width, height=height, sh_degree=sh_degree, render_mode=render_mode,
            packed=False, near_plane=DEFAULT_NEAR_PLANE, backgrounds=background,
            radius_clip=DEFAULT_RADIUS_CLIP, rasterize_mode="classic",
        )
        return rendering, alpha

    @staticmethod
    def _store_views(images, depths, alphas, batch_idx, indices, rendering, alpha):
        """Restore camera order from a [views,H,W,4] renderer result."""
        rgb, depth = rendering.split([3, 1], dim=-1)
        images[batch_idx, indices] = rgb.permute(0, 3, 1, 2).clamp(0.0, 1.0)
        depths[batch_idx, indices] = depth.squeeze(-1)
        alphas[batch_idx, indices] = alpha.squeeze(-1)

    def prepare_motion(self, gaussians: Gaussians) -> Gaussians:
        if self.cfg.motion_directions == "forward" and gaussians.ms3_fwd is not None:
            return replace(gaussians, ms3_bwd=-gaussians.ms3_fwd,
                           omega_bwd=None if gaussians.omega_fwd is None else -gaussians.omega_fwd)
        return gaussians

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, 'batch view 4 4'],
        intrinsics: Float[Tensor, 'batch view 3 3'],
        image_shape: tuple[int, int],
        ts: Float[Tensor, 'batch view'] | None = None,
    ) -> DecoderOutput:
        """
        Render images and depths from Gaussian splats using CUDA rasterization.
        Args:
            gaussians: Input Gaussians
            extrinsics: [B, V, 4, 4] camera extrinsics
            intrinsics: [B, V, 3, 3] camera intrinsics (normalized)
            image_shape: (H, W)
            ts: [B, V] Optional timestamps for temporal Gaussians
        Returns:
            DecoderOutput with color, depth, alpha
        """
        gaussians = self.prepare_motion(gaussians)
        B, V, _, _ = intrinsics.shape
        H, W = image_shape
        device = gaussians.means.device
        if gaussians.valid_mask is not None:
            from ff4dgs.model.intra_gs_select import take_sample
            outputs = [self.forward(
                take_sample(gaussians, b, gaussians.valid_mask[b]),
                extrinsics[b:b + 1], intrinsics[b:b + 1], image_shape,
                None if ts is None else ts[b:b + 1]) for b in range(B)]
            return DecoderOutput(**{key: torch.cat([getattr(o, key) for o in outputs], dim=0)
                                    for key in ("color", "depth", "alpha")})
        if gaussians.means.shape[1] == 0:
            from dataclasses import fields
            # Preserve a zero gradient path even when an entire bank is rejected.
            zero = sum(x.sum() * 0 for f in fields(gaussians)
                       if isinstance((x := getattr(gaussians, f.name)), Tensor) and x.is_floating_point())
            color = self.background_color.to(device).view(1, 1, 3, 1, 1).expand(B, V, 3, H, W) + zero
            empty = torch.zeros((B, V, H, W), device=device, dtype=torch.float32) + zero
            return DecoderOutput(color=color, depth=empty, alpha=empty)
        is_4d = gaussians.is_4d()

        # The head already bounds scales relative to source depth, focal length and stride.
        # An absolute world-space cap would shrink distant splats and zero their scale gradients.
        scales = gaussians.scales.float().clamp_min(0)
        features = gaussians.harmonics.permute(0, 1, 3, 2).contiguous().float()
        sh_degree = int(sqrt(features.shape[-2])) - 1
        background = self.background_color.to(device).unsqueeze(0)
        if self.cfg.random_background and self.training and torch.is_grad_enabled():
            background = torch.rand_like(background)

        # Prepare opacity SH if available
        opacity_sh_features = None
        if gaussians.opacity_sh is not None:
            opacity_sh_features = gaussians.opacity_sh.unsqueeze(-1).float()

        # Prepare camera matrices
        viewmats = extrinsics.float().inverse().unsqueeze(2).contiguous()
        Ks = intrinsics.float().unsqueeze(2).contiguous()

        # Allocate output buffers
        rendered_imgs   = torch.zeros(B, V, 3, H, W, device=device, dtype=torch.float32)
        rendered_depths = torch.zeros(B, V, H, W, device=device, dtype=torch.float32)
        rendered_alphas = torch.zeros(B, V, H, W, device=device, dtype=torch.float32)

        dynamic = is_4d and ts is not None
        # Equal-valued trainable timestamps still need independent per-view derivatives.
        group_views = self.cfg.group_same_timestamps and not (dynamic and ts.requires_grad)

        # Main render loop
        for i in range(B):
            if self.cfg.reuse_static_attributes:
                scale_chunk = scales[i].unsqueeze(0)
                color_chunk = features[i].unsqueeze(0)
            else:
                scale_chunk = scales[i].unsqueeze(0).expand(self.chunk_size, -1, -1).contiguous().float()
                color_chunk = features[i].unsqueeze(0).expand(self.chunk_size, -1, -1, -1).contiguous().float()
            background_chunk = background.expand(self.chunk_size, -1, -1).contiguous().float()

            if group_views:
                if dynamic:
                    # One host transfer to partition exact timestamp values across all cameras.
                    # Representatives retain their original dtype/value; no time quantization.
                    groups = {}
                    for view_idx, value in enumerate(ts[i].detach().cpu().tolist()):
                        groups.setdefault(value, []).append(view_idx)
                    view_groups = groups.values()
                else:
                    view_groups = [list(range(V))]

                # Forward temporaries hold one timestamp per group; autograd can retain
                # saved tensors from earlier groups until backward.
                for group in view_groups:
                    if dynamic:
                        transformed = gaussians.transform_to_target_time(
                            batch_idx=i, ts=ts[i, group[0]:group[0] + 1].unsqueeze(0).to(device),
                        )
                        xyz = transformed["means"][0]
                        rot = transformed["rotations"][0]
                        op = transformed["opacities"][0]
                        marg = transformed["marginal"][0]
                    else:
                        xyz, rot, op = gaussians.means[i], gaussians.rotations[i], gaussians.opacities[i]
                        marg = None

                    for start_idx in range(0, len(group), self.chunk_size):
                        indices = group[start_idx:start_idx + self.chunk_size]
                        count = len(indices)
                        chunk_viewmats = viewmats[i, indices, 0]
                        chunk_Ks = Ks[i, indices, 0]
                        op_chunk = op.unsqueeze(0).expand(count, -1)
                        if opacity_sh_features is not None:
                            op_chunk = self._apply_opacity_sh(
                                gaussians.opacities[i].unsqueeze(0).expand(count, -1) if marg is not None else op_chunk,
                                xyz.unsqueeze(0).expand(count, -1, -1),
                                opacity_sh_features[i], chunk_viewmats, sh_degree, count,
                                None if marg is None else marg.unsqueeze(0).expand(count, -1),
                            )

                        # gsplat 1.5.2 opacities are [N], so view-dependent opacity requires
                        # separate calls. SH color coefficients [N,K,3] remain camera-aware
                        # inside gsplat when the shared scene can use one multiview call.
                        multiview = opacity_sh_features is None
                        camera_slices = [slice(None)] if multiview else [
                            slice(j, j + 1) for j in range(count)
                        ]
                        chunk_renderings, chunk_alphas = [], []
                        for camera_slice in camera_slices:
                            view_idx = 0 if multiview else camera_slice.start
                            static_idx = 0 if self.cfg.reuse_static_attributes else view_idx
                            rendering_view, alpha_view = self._rasterize_scene(render_mode=self.cfg.render_mode,
                                means=xyz, rotations=rot, scales=scale_chunk[static_idx],
                                opacities=op_chunk[view_idx], colors=color_chunk[static_idx],
                                viewmats=chunk_viewmats[camera_slice], intrinsics=chunk_Ks[camera_slice],
                                background=background.expand(count if multiview else 1, -1),
                                image_shape=(H, W), sh_degree=sh_degree,
                            )
                            chunk_renderings.append(rendering_view)
                            chunk_alphas.append(alpha_view)
                        rendering = torch.cat(chunk_renderings)
                        alpha = torch.cat(chunk_alphas)
                        self._store_views(
                            rendered_imgs, rendered_depths, rendered_alphas, i, indices, rendering, alpha,
                        )
                continue

            # Chunked rasterization
            for start_idx in range(0, V, self.chunk_size):
                end_idx = min(start_idx + self.chunk_size, V)
                current_chunk_size = end_idx - start_idx

                if is_4d and ts is not None:
                    # Dynamic: transform Gaussians to target time for each view
                    transformed = gaussians.transform_to_target_time(
                        batch_idx=i,
                        ts=ts[i,start_idx:end_idx].unsqueeze(0).to(device),
                    )
                    xyz_chunk, rot_chunk, op_chunk = transformed["means"], transformed["rotations"], transformed["opacities"]
                    marg_chunk = transformed["marginal"]
                else:
                    # Static: use original Gaussians
                    xyz_chunk = gaussians.means[i].unsqueeze(0).expand(current_chunk_size, -1, -1)
                    rot_chunk = gaussians.rotations[i].unsqueeze(0).expand(current_chunk_size, -1, -1)
                    op_chunk  = gaussians.opacities[i].unsqueeze(0).expand(current_chunk_size, -1)
                    marg_chunk = None

                # Apply view-dependent opacity SH
                if opacity_sh_features is not None:
                    op_chunk = self._apply_opacity_sh(
                        gaussians.opacities[i].unsqueeze(0).expand(current_chunk_size, -1) if marg_chunk is not None else op_chunk,
                        xyz_chunk, opacity_sh_features[i],
                        viewmats[i, start_idx:end_idx, 0], sh_degree, current_chunk_size, marg_chunk,
                    )

                # gsplat 1.5.2 accepts one [N,3] Gaussian set and [C,4,4]
                # cameras. Each 4D view has its own time-transformed set, so
                # submit those independent scenes individually, keeping the
                # matching camera and all Gaussian/SH attributes together.
                chunk_renderings, chunk_alphas = [], []
                for view_idx in range(current_chunk_size):
                    static_idx = 0 if self.cfg.reuse_static_attributes else view_idx
                    rendering_view, alpha_view = self._rasterize_scene(render_mode=self.cfg.render_mode,
                        means=xyz_chunk[view_idx], rotations=rot_chunk[view_idx],
                        scales=scale_chunk[static_idx], opacities=op_chunk[view_idx],
                        colors=color_chunk[static_idx],
                        viewmats=viewmats[i, start_idx + view_idx],
                        intrinsics=Ks[i, start_idx + view_idx], background=background_chunk[view_idx],
                        image_shape=(H, W), sh_degree=sh_degree,
                    )
                    chunk_renderings.append(rendering_view)
                    chunk_alphas.append(alpha_view)
                rendering = torch.stack(chunk_renderings)
                alpha = torch.stack(chunk_alphas)

                self._store_views(
                    rendered_imgs, rendered_depths, rendered_alphas, i, slice(start_idx, end_idx),
                    rendering.squeeze(1), alpha.squeeze(1),
                )

        return DecoderOutput(
            color=rendered_imgs,
            depth=rendered_depths,
            alpha=rendered_alphas,
        )
