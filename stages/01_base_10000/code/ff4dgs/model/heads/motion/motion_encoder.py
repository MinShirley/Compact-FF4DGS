"""Motion encoder using self-attention blocks.

This module implements motion encoding by concatenating consecutive frame
pairs and processing them with plain self-attention. A learnable temporal
embedding encodes frame positions. Processed tokens are shared for both
forward and backward velocity prediction.
"""

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from jaxtyping import Float

from einops import rearrange
from ff4dgs.model.backbone.types import LayerTokens
from ff4dgs.model.heads.motion.velocity_dpt_head import VelocityDPTHead
from ff4dgs.model.encoder.types import CameraPoseDict, DepthDict, OpticalFlowDict, SceneInput
from ff4dgs.utils.lifespan import bounded_lifespan_radius, log_lifespan_excess, log_lifespan_radius


def fill_pair_boundaries(fwd: tuple, bwd: tuple, idx_fwd: Tensor, idx_bwd: Tensor, num_views: int):
    """Scatter per-pair head outputs (velocity, omega, radius, flow, prob, depth change) back to all views.

    fwd holds frames 0..F-2 of every camera, bwd frames 1..F-1. A camera's last frame has no forward
    pair and its first frame no backward pair: constant motion is assumed there, so the missing
    vectors (velocity, omega, flow) are the negated opposite direction and the scalars (temporal
    radius, motion probability) are copied. Middle frames keep both of their own predictions."""
    def scatter(valid, idx):
        full = valid.new_zeros((valid.shape[0], num_views, *valid.shape[2:]))
        full[:, idx] = valid
        return full

    has_fwd = torch.zeros(num_views, dtype=torch.bool, device=idx_fwd.device)
    has_fwd[idx_fwd] = True
    has_bwd = torch.zeros_like(has_fwd)
    has_bwd[idx_bwd] = True
    out_fwd, out_bwd = [], []
    for k, (f, b) in enumerate(zip(fwd, bwd)):
        f, b = scatter(f, idx_fwd), scatter(b, idx_bwd)
        sign = -1.0 if k in (0, 1, 3, 5) else 1.0  # velocity, omega, flow, depth change flip; radius, prob copy
        shape = (1, num_views) + (1,) * (f.dim() - 2)
        f_full = torch.where(has_fwd.view(shape), f, sign * b)
        b_full = torch.where(has_bwd.view(shape), b, sign * f)
        out_fwd.append(f_full)
        out_bwd.append(b_full)
    return tuple(out_fwd), tuple(out_bwd)


@dataclass
class MotionEncoderCfg:
    num_heads: int = 16
    num_layers: int = 1
    mlp_ratio: float = 4.0
    use_checkpoint: bool = True
    # legacy: raw time residual; bounded: differentiable log-space soft bound on its multiplier;
    # log: channel 8 + lifespan_log_offset is ln(radius / interval), straight-through clamped to
    # [ln min_ratio, ln K] (forward stays in range, backward slope 1 everywhere).
    lifespan_mode: Literal["legacy", "bounded", "log"] = "legacy"
    lifespan_k: float = 64.0
    lifespan_min_ratio: float = 0.25
    # ln 1.4 - 0.14: the split15k init's channel-8 bias is ~0.14, so the first radius is ~1.4 intervals
    lifespan_log_offset: float = math.log(1.4) - 0.14
    # log mode only: keep the forward and backward radii separate (half-Gaussian marginals) instead
    # of their geometric mean; the halves the head never computes (a chunk's first-frame backward,
    # last-frame forward) are zero, i.e. those GS do not exist before / after their own time.
    lifespan_split: bool = False

    def __post_init__(self) -> None:
        if self.lifespan_mode not in ("legacy", "bounded", "log"):
            raise ValueError(f"unknown lifespan_mode {self.lifespan_mode!r}")
        if not (math.isfinite(self.lifespan_k) and math.isfinite(self.lifespan_min_ratio)
                and 0 < self.lifespan_min_ratio < self.lifespan_k):
            raise ValueError("lifespan bounds need finite 0 < lifespan_min_ratio < lifespan_k")
        if self.lifespan_split and self.lifespan_mode != "log":
            raise ValueError("lifespan_split needs lifespan_mode=log")


class MotionEncoder(nn.Module):
    """Motion encoding with self-attention and multi-scale DPT head."""

    def __init__(
        self,
        cfg: MotionEncoderCfg,
        embed_dim: int,
        num_export_layers: int,
        patch_size: int,
        vit_block: type[nn.Module],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_export_layers = num_export_layers
        self.use_checkpoint = cfg.use_checkpoint
        self.lifespan_stats = None
        self.lifespan_excess = None  # log mode: [N] per-direction distance of ln(r/d) outside its range
        self.lifespan_interval = None  # log mode: [B, V] mean fwd/bwd context interval d
        self.lifespan_fwd = None  # lifespan_split: [B, V, H, W] forward radius (cov_t channel = backward)

        # Independent self-attention block stack per token layer
        self.layer_blocks = nn.ModuleList([
            nn.ModuleList([
                vit_block(dim=embed_dim, num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio)
                for _ in range(cfg.num_layers)
            ])
            for _ in range(num_export_layers)
        ])

        # Learnable temporal embedding: index 0 = current, index 1 = neighbour
        self.temporal_embed = nn.Parameter(torch.zeros(2, embed_dim))
        nn.init.trunc_normal_(self.temporal_embed, std=0.02)

        # Velocity DPT head for predicting per-pixel motion from processed tokens.
        self.velocity_head = VelocityDPTHead(
            dim_in=embed_dim,
            patch_size=patch_size,
        )

    def forward(
        self,
        scene_input: SceneInput,
        layers_tokens: list[LayerTokens],
        camera_pose: CameraPoseDict,
        depth: DepthDict,
    ) -> tuple[
        Float[Tensor, "batch view 13 height width"],
        OpticalFlowDict
    ]:
        """Predict per-pixel motion from multi-scale backbone tokens.

        Args:
            scene_input:   Input images, timestamps, and camera layout.
            layers_tokens: Multi-scale backbone token list, one entry per exported layer.
            camera_pose:   Extrinsics (w2c) and intrinsics for each view.
            depth:         Depth map from the depth head; used to unproject pixel displacements.

        Returns:
            motion:       Per-pixel motion tensor [B, V, 13, H, W].
                          Layout: [cov_t(1), vel_fwd(3), vel_bwd(3), omega_fwd(3), omega_bwd(3)].
            optical_flow: Dict with keys motion_flow_fwd/bwd [B,V,2,H,W] and
                          motion_prob_fwd/bwd [B,V,H,W].
        """
        image_size = scene_input.image.shape[-2:]
        B, V, *_ = scene_input.image.shape
        F = V // scene_input.num_cameras
        self.lifespan_stats = None
        self.lifespan_excess = None  # log mode: [N] per-direction distance of ln(r/d) outside its range
        self.lifespan_interval = None  # log mode: [B, V] mean fwd/bwd context interval d
        self.lifespan_fwd = None  # lifespan_split: [B, V, H, W] forward radius (cov_t channel = backward)

        # No temporal motion when timestamps are absent or sequence is a single frame.
        if scene_input.timestamps is None or F == 1:
            S  = layers_tokens[0][0].shape[1]
            device, dtype = scene_input.image.device, scene_input.image.dtype
            zero_motion = torch.zeros((B, S, 13, *image_size), device=device, dtype=dtype)
            zero_flow   = torch.zeros((B, V, 2,  *image_size), device=device, dtype=dtype)
            zero_prob   = torch.zeros((B, V,     *image_size), device=device, dtype=dtype)
            return zero_motion, {
                "motion_flow_fwd": zero_flow, "motion_flow_bwd": zero_flow,
                "motion_prob_fwd": zero_prob, "motion_prob_bwd": zero_prob,
                "motion_dz_fwd": zero_prob, "motion_dz_bwd": zero_prob,
            }

        # Run self-attention motion blocks on each exported token layer.
        fwd_processed, bwd_processed = [], []
        for layer_idx in range(self.num_export_layers):
            tokens = layers_tokens[layer_idx][0].float()  # [B, S, N, C]; fp32 head on bf16 backbone tokens
            fwd, bwd = self._run_motion_blocks(tokens, scene_input.num_cameras, layer_idx)
            fwd_processed.append(fwd)
            bwd_processed.append(bwd)

        # Time deltas: pad boundaries by repeating the last/first interval.
        ts   = scene_input.timestamps.view(B, scene_input.num_cameras, F)
        diff = ts[:, :, 1:] - ts[:, :, :-1]  # [B, C, F-1]
        dt_fwd = torch.cat([diff, diff[:, :, -1:]], dim=2).view(B, V)
        dt_bwd = torch.cat([diff[:, :, :1], diff],  dim=2).view(B, V)

        # The head only runs where a real frame pair exists: forward on frames 0..F-2, backward on
        # frames 1..F-1 of every camera. The last frame's forward and the first frame's backward
        # (no pair, zero tokens, never supervised) are filled from the opposite direction below.
        C, device = scene_input.num_cameras, scene_input.image.device
        frames = torch.arange(V, device=device) % F
        idx_fwd = torch.nonzero(frames < F - 1).squeeze(1)
        idx_bwd = torch.nonzero(frames > 0).squeeze(1)

        def run(processed, idx, dt):
            raw = self.velocity_head([t[:, idx] for t in processed], None, scene_input.image[:, idx], 0, image_size)
            pose = {k: (v[:, idx] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == V else v)
                    for k, v in camera_pose.items()}
            return self._compute_velocity(raw, depth["depth"][:, idx], pose, dt[:, idx])

        out_fwd, out_bwd = run(fwd_processed, idx_fwd, dt_fwd), run(bwd_processed, idx_bwd, dt_bwd)
        if self.cfg.lifespan_mode == "log":
            # Barrier input: each real pair's own z (before averaging and boundary copies), so a large
            # +/- pair cannot cancel in the mean and copied boundary values are not counted twice.
            self.lifespan_excess = log_lifespan_excess(torch.cat([out_fwd[2].flatten(), out_bwd[2].flatten()]),
                                                       self.cfg.lifespan_min_ratio, self.cfg.lifespan_k)
        (vel_fwd, omega_fwd, cov_t_fwd, flow_fwd, prob_fwd, dz_fwd), (vel_bwd, omega_bwd, cov_t_bwd, flow_bwd, prob_bwd, dz_bwd) = \
            fill_pair_boundaries(out_fwd, out_bwd, idx_fwd, idx_bwd, V)

        optical_flow: OpticalFlowDict = {
            "motion_flow_fwd": flow_fwd, "motion_flow_bwd": flow_bwd,
            "motion_prob_fwd": prob_fwd, "motion_prob_bwd": prob_bwd,
            "motion_dz_fwd": dz_fwd, "motion_dz_bwd": dz_bwd,
        }

        cov_t = (cov_t_fwd + cov_t_bwd) / 2
        dt = ((dt_fwd + dt_bwd) / 2)[:, :, None, None]
        if self.cfg.lifespan_mode == "bounded":
            # Average signed radii BEFORE abs/square; soft-bound without detaching channel 8.
            cov_t, self.lifespan_stats = bounded_lifespan_radius(
                cov_t, dt, self.cfg.lifespan_min_ratio, self.cfg.lifespan_k)
        elif self.cfg.lifespan_mode == "log" and self.cfg.lifespan_split:
            # Separate halves, each on its own interval; missing halves (no pair) are zero.
            exists_f = (frames < F - 1).view(1, V, 1, 1).float()
            exists_b = (frames > 0).view(1, V, 1, 1).float()
            z = torch.cat([cov_t_fwd[:, idx_fwd].flatten(), cov_t_bwd[:, idx_bwd].flatten()]).float()
            self.lifespan_interval = dt.reshape(B, V)
            r_f = log_lifespan_radius(cov_t_fwd, dt_fwd[:, :, None, None], self.cfg.lifespan_min_ratio,
                                      self.cfg.lifespan_k) * exists_f
            r_b = log_lifespan_radius(cov_t_bwd, dt_bwd[:, :, None, None], self.cfg.lifespan_min_ratio,
                                      self.cfg.lifespan_k) * exists_b
            self.lifespan_fwd = r_f
            cov_t = r_b
            with torch.no_grad():
                lo, hi = math.log(self.cfg.lifespan_min_ratio), math.log(self.cfg.lifespan_k)
                self.lifespan_stats = {"near_upper_ratio": (z > hi).float().mean(),
                                       "near_lower_ratio": (z < lo).float().mean(),
                                       "pair_outside_ratio": (self.lifespan_excess > 0).float().mean()}
        elif self.cfg.lifespan_mode == "log":
            # cov_t holds z = ln(r/d) here; the mean over directions is the geometric mean multiplier.
            z = cov_t.float()
            self.lifespan_interval = dt.reshape(B, V)
            cov_t = log_lifespan_radius(z, dt, self.cfg.lifespan_min_ratio, self.cfg.lifespan_k)
            with torch.no_grad():
                lo, hi = math.log(self.cfg.lifespan_min_ratio), math.log(self.cfg.lifespan_k)
                self.lifespan_stats = {"near_upper_ratio": (z > hi).float().mean(),
                                       "near_lower_ratio": (z < lo).float().mean(),
                                       "pair_outside_ratio": (self.lifespan_excess > 0).float().mean()}
        if self.cfg.lifespan_mode != "legacy":  # legacy keeps its exact (stat-free) behaviour
            with torch.no_grad():   # radius in context intervals, before the adapter's caps
                flat = (cov_t.float().abs() / dt.float().clamp_min(1e-8)).flatten()
                if self.lifespan_fwd is not None:   # split: existing halves of both directions
                    both = torch.cat([(cov_t / dt_bwd[:, :, None, None])[:, idx_bwd].flatten(),
                                      (self.lifespan_fwd / dt_fwd[:, :, None, None])[:, idx_fwd].flatten()])
                    flat = both.float()
                q = torch.quantile(flat[::max(1, flat.numel() // 200000)],
                                   torch.tensor([.1, .5, .9], device=flat.device))
                self.lifespan_stats = {**(self.lifespan_stats or {}),
                                       "ratio_p10": q[0], "ratio_p50": q[1], "ratio_p90": q[2]}

        # layout: [cov_t(1), vel_fwd(3), vel_bwd(3), omega_fwd(3), omega_bwd(3)]
        motion = torch.cat([
            cov_t.unsqueeze(2),
            vel_fwd,
            vel_bwd,
            omega_fwd,
            omega_bwd,
        ], dim=2)
        return motion, optical_flow

    def _compute_velocity(
        self,
        raw_preds: Float[Tensor, "batch view 9 height width"],
        Z_1: Float[Tensor, "batch view height width"],
        camera_pose: CameraPoseDict,
        dt: Float[Tensor, "batch view"],
    ) -> tuple[
        Float[Tensor, "batch view 3 height width"],
        Float[Tensor, "batch view 3 height width"],
        Float[Tensor, "batch view height width"],
        Float[Tensor, "batch view 2 height width"],
        Float[Tensor, "batch view height width"],
    ]:
        """Convert raw head predictions to world-space velocity.

        Channels in raw_preds: [du, dv, dZ, omega(4), motion_prob, cov_t].

        Returns:
            velocity:    [B, V, 3, H, W] world-space velocity (xyz).
            omega:       [B, V, 3, H, W] angular velocity channels (first 3 of 4 used).
            cov_t:       [B, V, H, W]    temporal covariance.
            motion_flow: [B, V, 2, H, W] pixel-space flow.
            motion_prob: [B, V, H, W]    per-pixel motion probability.
            depth_change:[B, V, H, W]    relative depth change dZ / Z over one context interval.
        """
        _, V, _, H, W = raw_preds.shape

        # Invert w2c rotation to get camera-to-world rotation matrix
        R_c2w       = camera_pose["extrinsic_w2c"][:, :, :3, :3].transpose(-1, -2)
        motion_prob = torch.sigmoid(raw_preds[:, :, 7])
        omega       = raw_preds[:, :, 3:6]
        if self.cfg.lifespan_mode == "log":   # ln(radius / interval), see MotionEncoderCfg
            cov_t   = raw_preds[:, :, 8] + self.cfg.lifespan_log_offset
        else:
            cov_t   = dt[:, :, None, None].repeat(1, 1, H, W) + raw_preds[:, :, 8]

        # tanh keeps displacements bounded: du in [-W, W], dv in [-H, H], dZ in [-1, 1]
        du = torch.tanh(raw_preds[:, :, 0]) * W * motion_prob
        dv = torch.tanh(raw_preds[:, :, 1]) * H * motion_prob
        dZ = torch.tanh(raw_preds[:, :, 2]) * motion_prob
        motion_flow = torch.stack([du, dv], dim=2)

        # Pixel coordinate grid for frame t1
        v_grid, u_grid = torch.meshgrid(
            torch.arange(H, device=raw_preds.device, dtype=raw_preds.dtype),
            torch.arange(W, device=raw_preds.device, dtype=raw_preds.dtype),
            indexing='ij',
        )

        intrinsic = camera_pose["intrinsic"]
        fx = intrinsic[:, :, 0, 0, None, None]
        fy = intrinsic[:, :, 1, 1, None, None]
        cx = intrinsic[:, :, 0, 2, None, None]
        cy = intrinsic[:, :, 1, 2, None, None]

        # Unproject t1 and t2 pixels to camera space, then take the difference
        Z2 = (Z_1 + dZ).clamp(min=1e-6)
        dX = ((u_grid + du - cx) * Z2 - (u_grid - cx) * Z_1) / fx
        dY = ((v_grid + dv - cy) * Z2 - (v_grid - cy) * Z_1) / fy
        disp_cam = torch.stack([dX, dY, Z2 - Z_1], dim=-1)  # [B, V, H, W, 3]

        # Rotate displacement to world space and divide by dt to get velocity
        disp_world = torch.einsum('bvij,bvhwj->bvhwi', R_c2w, disp_cam)
        velocity = disp_world / dt[:, :, None, None, None].clamp(min=1e-6)
        depth_change = dZ / Z_1.clamp(min=1e-6)  # relative depth change dZ / Z (static depth term)
        return velocity.permute(0, 1, 4, 2, 3), omega, cov_t, motion_flow, motion_prob, depth_change

    def _run_motion_blocks(
        self,
        patch_tokens: Float[Tensor, "batch seq tokens dim"],
        num_cameras: int,
        layer_idx: int,
    ) -> tuple[
        Float[Tensor, "batch seq tokens dim"],      # forward-motion tokens
        Float[Tensor, "batch seq tokens dim"],      # backward-motion tokens
    ]:
        """Run self-attention blocks on paired tokens to produce forward and backward motion tokens.

        Returns:
            fwd_tokens: Forward-motion tokens [B, S, N, D].
            bwd_tokens: Backward-motion tokens [B, S, N, D].
        """
        B, S, N, D = patch_tokens.shape
        C = num_cameras
        F = S // C  # frames per camera
        P = F - 1   # consecutive frame pairs

        # For each of the P consecutive pairs, concatenate curr and nxt frame tokens
        # across all cameras and attend jointly: [(B*P), 2*C*N, D]
        tokens = patch_tokens.view(B, C, F, N, D)
        curr = rearrange(tokens[:, :, :P], 'b c p n d -> (b p) (c n) d') + self.temporal_embed[0]
        nxt  = rearrange(tokens[:, :, 1:], 'b c p n d -> (b p) (c n) d') + self.temporal_embed[1]
        pairs = torch.cat([curr, nxt], dim=1)

        for block in self.layer_blocks[layer_idx]:
            if self.use_checkpoint:
                pairs = checkpoint(block, pairs, use_reentrant=False)
            else:
                pairs = block(pairs)
        assert pairs is not None, "Motion blocks returned None"

        # Split processed pairs back into curr/nxt halves
        curr_proc, nxt_proc = pairs.split(C * N, dim=1)

        # fwd[t] = curr tokens from pair (t, t+1); last frame has no next
        # bwd[t] = nxt  tokens from pair (t-1, t); first frame has no prev
        fwd = torch.zeros(B, C, F, N, D, device=patch_tokens.device, dtype=patch_tokens.dtype)
        bwd = torch.zeros(B, C, F, N, D, device=patch_tokens.device, dtype=patch_tokens.dtype)
        fwd[:, :, :P] = rearrange(curr_proc, '(b p) (c n) d -> b c p n d', b=B, c=C)
        bwd[:, :, 1:] = rearrange(nxt_proc,  '(b p) (c n) d -> b c p n d', b=B, c=C)

        return fwd.view(B, S, N, D), bwd.view(B, S, N, D)
