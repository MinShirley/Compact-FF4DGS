"""NoPo4D encoder: lifts multi-view images into 4D Gaussians, one time chunk after another.

Design:
  - DA3 geometry (NoPo4D weights, blocks 0-7 frozen) reads the anchor/previous KV cache. The
    motion head reads either a separate motion branch (motion_feature_source "split": blocks
    motion_split_start-23, no cross-chunk cache), the geometry blocks rerun without the cache
    ("tied") or the geometry tokens ("shared").
  - Poses (c2w) and depth are not detached: rendering and the other losses reach the geometry.
    Intrinsics are gradient-free downstream (fixed-K policy: gsplat has no K derivative).
  - Time: chunk-local [0, 1] time (upstream NoPo4D) drives the NoPo4D time token (geometry with
    backbone.time_token, and the split/tied motion pass), velocities, lifetimes and Gaussian t;
    optional frame-index RoPE (backbone.frame_rope) and the FineSplat tower use temporal_frame.
  - Cameras: fixed_anchor_pose uses the anchor chunk's per-camera mean rig for every chunk;
    otherwise every view of a camera uses that camera's first-frame pose of its chunk.
"""

from dataclasses import replace

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from ff4dgs.geometry.camera import (
    affine_inverse,
    normalize_condition_poses,
    extri_intri_to_pose_encoding,
    pose_encoding_to_extri_intri,
)

from ff4dgs.utils.chunks import cat_gaussians, cat_views, chunk_view_indices
from ff4dgs.utils.temporal import attach_chunk_time, chunk_local_time

from ff4dgs.model.backbone.kv_cache import KVCache
from ff4dgs.model.heads.appearance.appearance_tower import AppearanceKVCache
from ff4dgs.model.heads.gaussian import GaussianAdapter, GaussianHead
from ff4dgs.model.heads.motion import MotionEncoder
from ff4dgs.model.backbone.types import Backbone, LayerTokens
from ff4dgs.model.encoder.config import EncoderNoPo4DCfg
from ff4dgs.model.encoder.types import CameraPoseDict, DepthDict, Encoder, EncoderOutput, SceneInput

MOTION_FEATURE_SOURCES = ("split", "shared", "tied")


def _frame_offsets(temporal_frame: Tensor | None, images: Tensor) -> Tensor:
    if temporal_frame is None or temporal_frame.shape != images.shape[:2]:
        raise ValueError("temporal_frame [batch, view] (source frame offsets) is required")
    temporal_frame = temporal_frame.to(device=images.device, dtype=torch.float32)
    if not torch.isfinite(temporal_frame).all():
        raise ValueError("temporal_frame must contain finite frame offsets")
    return temporal_frame


def _homogeneous(c2w_3x4: Tensor) -> Tensor:
    """[..., 3, 4] -> [..., 4, 4] with a (0, 0, 0, 1) bottom row."""
    c2w = F.pad(c2w_3x4, (0, 0, 0, 1))
    c2w[..., -1, -1] = 1.0
    return c2w


def camera_pose_from_rig(c2w: Tensor, intrinsics: Tensor, image_size: tuple[int, int]) -> CameraPoseDict:
    """A given rig (c2w, pixel K) as the actual camera, not as a condition; gradients are kept."""
    w2c = affine_inverse(c2w)
    return {"extrinsic_c2w": c2w, "extrinsic_w2c": w2c, "intrinsic": intrinsics,
            "encodings": [extri_intri_to_pose_encoding(w2c, intrinsics, image_size)]}


def mean_pose_encoding(raw: Tensor) -> Tensor:
    """Temporal mean of raw DA3 pose encodings [..., frames, 9] = [T 3 | quat 4 | fov 2].

    Translation and FOV are averaged directly. Quaternions are normalised, sign-aligned to the
    first frame (q and -q are the same rotation; a plain coordinate mean can cancel to zero and
    make quat_to_mat divide by ~0), averaged and renormalised; a degenerate mean falls back to
    the first frame's quaternion. Gradients are kept."""
    t, q, fov = raw[..., :3], raw[..., 3:7], raw[..., 7:]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sign = torch.where((q * q[..., :1, :]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    q_mean = (q * sign).mean(-2)
    norm = q_mean.norm(dim=-1, keepdim=True)
    q_mean = torch.where(norm > 1e-6, q_mean / norm.clamp_min(1e-6), q[..., 0, :])
    return torch.cat((t.mean(-2), q_mean, fov.mean(-2)), dim=-1)


def _rig_of(camera_pose: CameraPoseDict, num_cameras: int) -> tuple[Tensor, Tensor]:
    """[B, num_cameras] c2w / K of a camera-major chunk whose views of a camera share one pose."""
    frames = camera_pose["extrinsic_c2w"].shape[1] // num_cameras
    return camera_pose["extrinsic_c2w"][:, ::frames], camera_pose["intrinsic"][:, ::frames]


def _camera_reduction(encoder) -> str:
    """Static rig of a chunk: per-camera "mean" with fixed_anchor_pose, else the "first" frame."""
    return "mean" if encoder.cfg.fixed_anchor_pose else "first"


class _DetachedWeights:
    """Calls a block with its parameters detached (tied motion pass without weight gradients)."""

    def __init__(self, block: torch.nn.Module):
        self.block = block

    def __call__(self, *args, **kwargs):
        params = {name: p.detach() for name, p in self.block.named_parameters()}
        return torch.func.functional_call(self.block, params, args, kwargs)


def _camera_head(backbone, scene_input: SceneInput,
                 layers_tokens: list[LayerTokens]) -> tuple[Tensor, Tensor, Tensor]:
    """Per-frame camera-head output: raw pose encodings [B, V, 9], decoded c2w [B, V, 4, 4] and
    pixel K [B, V, 3, 3] (not detached, not reduced)."""
    h, w = scene_input.image.shape[-2:]
    raw_pose_enc = backbone.camera_head(layers_tokens[-1][1].to(torch.float32))
    c2w_3x4, intrinsic_px = pose_encoding_to_extri_intri(raw_pose_enc, (h, w))
    return raw_pose_enc, _homogeneous(c2w_3x4), intrinsic_px


class EncoderNoPo4D(Encoder[EncoderNoPo4DCfg]):
    """Encodes multi-view images into 4D Gaussians with predicted camera poses."""

    def __init__(
        self,
        cfg: EncoderNoPo4DCfg,
        backbone: Backbone,
    ) -> None:
        super().__init__(cfg)
        self.backbone = backbone
        self._dtype = backbone.dtype

        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)
        self.gaussian_head = GaussianHead(
            cfg=cfg.gaussian_head,
            head_out_dim=self.gaussian_adapter.d_in_no_vel,
            gaussian_adapter=self.gaussian_adapter,
            image_mean=backbone.cfg.input_mean,
            image_std=backbone.cfg.input_std,
        )
        self.motion_encoder = MotionEncoder(
            cfg=cfg.motion_encoder,
            embed_dim=cfg.gaussian_head.dim_in,
            num_export_layers=backbone.num_export_layers,
            patch_size=cfg.gaussian_head.patch_size,
            vit_block=backbone.vit_block,
        )
        self.motion_split_start = cfg.motion_split_start
        if cfg.motion_feature_source not in MOTION_FEATURE_SOURCES:
            raise ValueError(f"Unknown motion_feature_source: {cfg.motion_feature_source}")
        self.motion_feature_source = cfg.motion_feature_source
        self.motion_tied_weight_grad = cfg.motion_tied_weight_grad
        # shared and tied own no motion blocks (tied reuses the geometry blocks at forward time).
        self.motion_backbone_blocks = backbone.make_motion_blocks(
            self.motion_split_start, shared=self.motion_feature_source != "split")

    def _motion_blocks(self):
        """Blocks of the motion pass: None (shared), the split copies, or the geometry blocks (tied)."""
        if self.motion_feature_source == "shared":
            return None
        if self.motion_feature_source == "split":
            return self.motion_backbone_blocks
        blocks = self.backbone._aggregator.pretrained.blocks[self.motion_split_start:]
        if self.motion_tied_weight_grad:
            return list(blocks)
        return [_DetachedWeights(b) for b in blocks]

    def initialize_missing_motion_blocks(self, loaded_keys) -> None:
        """Seed motion blocks missing from the checkpoint with the loaded geometry blocks."""
        loaded_keys = {key.removeprefix("model.") for key in loaded_keys}
        geometry = self.backbone._aggregator.pretrained.blocks
        with torch.no_grad():
            for index, block in enumerate(self.motion_backbone_blocks):
                state = block.state_dict()
                source = geometry[index + self.motion_split_start].state_dict()
                for name in state:
                    if f"encoder.motion_backbone_blocks.{index}.{name}" not in loaded_keys:
                        state[name].copy_(source[name])

    def _run_backbone(self, scene_input: SceneInput, kv_cache: KVCache | None,
                      motion_outputs: list) -> list[LayerTokens]:
        """Run the backbone and return per-layer (patch, camera) token pairs. The split/tied motion
        pass appends its own per-layer tokens to `motion_outputs`."""
        h, w = scene_input.image.shape[-2:]

        # Optionally condition the backbone camera encoder with known extrinsics and intrinsics.
        cam_token = None
        if scene_input.input_extrinsics is not None and scene_input.input_intrinsics is not None:
            with torch.no_grad(), torch.autocast(device_type=scene_input.image.device.type, enabled=False):
                c2w = normalize_condition_poses(scene_input.input_extrinsics, scene_input.num_cameras)
                cam_token = self.backbone.camera_enc(affine_inverse(c2w), scene_input.input_intrinsics.float(), (h, w))

        # Chunk-local time feeds the geometry time token (if backbone.time_token) and the
        # split/tied motion pass.
        local_time = chunk_local_time(scene_input.timestamps.float())[0]
        shared = self.motion_feature_source == "shared"
        return self.backbone.aggregator(
            scene_input.image,
            cam_token=cam_token,
            num_cameras=scene_input.num_cameras,
            kv_cache=kv_cache,
            temporal_frame=scene_input.temporal_frame,
            motion_blocks=self._motion_blocks(),
            motion_start=self.motion_split_start,
            motion_outputs=None if shared else motion_outputs,
            motion_timestamps=None if shared else local_time,
            timestamps=local_time,
        )

    def _predict_camera_poses(self, scene_input: SceneInput, layers_tokens: list[LayerTokens],
                              reduction: str = "first",
                              head: tuple[Tensor, Tensor, Tensor] | None = None) -> CameraPoseDict:
        """Static rig per call (= chunk). "first": every view of a camera gets the pose predicted
        for its first frame. "mean": the camera head's raw pose encodings are averaged over the
        camera's frames, then decoded. `encodings` stay per frame (pose distillation).
        `head`: an already computed `_camera_head` output of this chunk (not run again)."""
        _, v, _, h, w = scene_input.image.shape
        image_size = (h, w)
        views_per_cam = v // scene_input.num_cameras

        if head is None:
            head = _camera_head(self.backbone, scene_input, layers_tokens)
        raw_pose_enc, c2w, intrinsic_px = head
        w2c = affine_inverse(c2w)
        pose_enc = extri_intri_to_pose_encoding(w2c, intrinsic_px, image_size)

        if reduction == "mean":
            mean = mean_pose_encoding(
                raw_pose_enc.reshape(raw_pose_enc.shape[0], scene_input.num_cameras, views_per_cam, -1))
            c2w_mean, k_mean = pose_encoding_to_extri_intri(mean.repeat_interleave(views_per_cam, dim=1), image_size)
            c2w_mean = _homogeneous(c2w_mean)
            return {"extrinsic_c2w": c2w_mean, "extrinsic_w2c": affine_inverse(c2w_mean),
                    "intrinsic": k_mean, "encodings": [pose_enc]}
        if reduction != "first":
            raise ValueError(f"Unknown camera reduction: {reduction}")
        first = torch.arange(v, device=c2w.device) // views_per_cam * views_per_cam
        return {
            "extrinsic_c2w": c2w[:, first],
            "extrinsic_w2c": w2c[:, first],
            "intrinsic":     intrinsic_px[:, first],
            "encodings":     [pose_enc],
        }

    def _predict_depth_maps(
        self,
        scene_input: SceneInput,
        layers_tokens: list[LayerTokens],
    ) -> DepthDict:
        """Predict depth maps from backbone tokens."""
        _, _, _, h, w = scene_input.image.shape
        depth_output = self.backbone.depth_head(feats=layers_tokens, image_size=(h, w))
        return {"depth": depth_output["depth"], "depth_conf": depth_output.get("depth_conf")}

    def _run_heads(
        self,
        scene_input: SceneInput,
        layers_tokens: list[LayerTokens],
        run_gaussian_head: bool,
        appearance_cache: AppearanceKVCache | None,
        motion_layers_tokens: list[LayerTokens],
        fixed_camera: tuple[Tensor, Tensor] | None = None,
        camera_reduction: str = "first",
        return_camera_raw: bool = False,
    ) -> EncoderOutput:
        """Camera, depth, motion and Gaussian heads.

        The cameras (predicted, or `fixed_camera` = (c2w, K) per view, which skips the camera head)
        drive every head and rendering; input cameras only condition the backbone camera encoder
        (DA3 design). c2w and depth are not detached: the losses reach the geometry. K is detached
        (fixed-K gradient policy).

        return_camera_raw: also run the camera head (for a chunk with `fixed_camera` too) and
        return its per-frame c2w / pixel K in `camera_raw`, with all gradients (K included). Loss
        only (camera loss): the cameras used by the heads and rendering are unchanged."""
        head = _camera_head(self.backbone, scene_input, layers_tokens) if return_camera_raw else None
        camera_raw = None if head is None else {"extrinsic_c2w": head[1], "intrinsic": head[2]}
        if fixed_camera is None:
            camera_pose = self._predict_camera_poses(scene_input, layers_tokens, camera_reduction, head)
        else:
            camera_pose = camera_pose_from_rig(*fixed_camera, tuple(scene_input.image.shape[-2:]))
        # Fixed-K gradient policy: gsplat has no derivative w.r.t. the render Ks, so a live K would
        # get a surrogate gradient (unprojection without the matching projection term). K is
        # therefore gradient-free everywhere downstream (unprojection, motion, FineSplat ray map /
        # PRoPE / scale, rendering, the anchor rig); c2w keeps its gradients. `encodings` (raw
        # camera-head output, pose distillation) are unchanged.
        camera_pose = {**camera_pose, "intrinsic": camera_pose["intrinsic"].detach()}
        depth = self._predict_depth_maps(scene_input, layers_tokens)
        if not run_gaussian_head:
            return EncoderOutput(camera_pose=camera_pose, depth=depth, camera_raw=camera_raw)

        # Chunk-local time: motion, Gaussian time and lifetimes in [0, 1] over this chunk.
        local_ts, t0, span = chunk_local_time(scene_input.timestamps.float())
        scene_input = replace(scene_input, timestamps=local_ts.to(scene_input.timestamps.dtype))

        motion_tokens = layers_tokens if self.motion_feature_source == "shared" else motion_layers_tokens
        velocity, optical_flow = self.motion_encoder(scene_input, motion_tokens, camera_pose, depth)
        gaussians = self.gaussian_head(scene_input, camera_pose, depth, velocity=velocity,
                                       appearance_cache=appearance_cache,
                                       lifespan_interval=getattr(self.motion_encoder, "lifespan_interval", None),
                                       lifespan_fwd=getattr(self.motion_encoder, "lifespan_fwd", None))
        lifespan_stats = {**(getattr(self.motion_encoder, "lifespan_stats", None) or {}),
                          **(getattr(getattr(self, "gaussian_adapter", None), "lifespan_stats", None) or {})}
        if lifespan_stats and "motion_cap_active_ratio" not in lifespan_stats:
            lifespan_stats["motion_cap_active_ratio"] = gaussians.means.new_zeros(())
        return EncoderOutput(
            gaussians=attach_chunk_time(gaussians, t0, span),
            camera_pose=camera_pose,
            depth=depth,
            optical_flow=optical_flow,
            camera_raw=camera_raw,
            lifespan_stats=[lifespan_stats] if lifespan_stats else None,
            lifespan_excess=(None if getattr(self.motion_encoder, "lifespan_excess", None) is None
                             else [self.motion_encoder.lifespan_excess]),
        )

    def forward(
        self,
        images: Float[Tensor, "batch view 3 height width"],
        timestamps: Float[Tensor, "batch view"],
        temporal_frame: Float[Tensor, "batch view"],
        run_gaussian_head: bool = True,
        num_cameras: int = 1,
        input_extrinsics: Float[Tensor, "batch view 4 4"] | None = None,
        input_intrinsics: Float[Tensor, "batch view 3 3"] | None = None,
        num_chunks: int | list[int] = 1,
        return_camera_raw: bool = False,
    ) -> EncoderOutput:
        """Encode a camera-major window as `num_chunks` time chunks, one after another.

        Each camera's frames are split into consecutive chunks (ff4dgs.utils.chunks). Chunk k's
        geometry and appearance-tower global attention also read the anchor (first) and previous
        chunk's keys/values (gradients flow through them); a split motion branch sees its own chunk
        only. Caches are created here, so every forward starts empty. Outputs are merged back into
        view order; Gaussians of all chunks are concatenated (`gaussian_chunk_counts`).

        fixed_anchor_pose: the anchor (first chunk) runs unconditioned with mean cameras; that rig
        (not detached) is the camera of every later chunk, whose camera head is skipped.

        return_camera_raw (training/validation with the camera loss only): every chunk also runs
        the camera head and `camera_raw` holds each context view's own per-frame prediction (c2w,
        pixel K, live gradients, view order). Rig, Gaussians and renders are unchanged.
        """
        temporal_frame = _frame_offsets(temporal_frame, images)
        chunks = chunk_view_indices(images.shape[1], num_cameras, num_chunks)
        cache = KVCache(policy="anchor_previous")
        appearance_cache = AppearanceKVCache(policy="anchor_previous")
        sel = lambda t, idx: None if t is None else t[:, idx]
        fixed = self.cfg.fixed_anchor_pose
        if fixed and (input_extrinsics is not None or input_intrinsics is not None):
            raise ValueError("fixed_anchor_pose derives its cameras from the anchor; no camera conditions")
        outs, rig = [], None
        for idx in chunks:
            fixed_camera = None
            if rig is not None:
                frames = len(idx) // num_cameras
                fixed_camera = tuple(value.repeat_interleave(frames, dim=1) for value in rig)
            out = self._encode(images[:, idx], sel(timestamps, idx), sel(temporal_frame, idx), run_gaussian_head,
                               num_cameras, sel(input_extrinsics, idx), sel(input_intrinsics, idx),
                               kv_cache=cache, appearance_cache=appearance_cache,
                               fixed_camera=fixed_camera, return_camera_raw=return_camera_raw)
            outs.append(out)
            if fixed and rig is None:
                rig = _rig_of(out.camera_pose, num_cameras)  # gradients flow back to the anchor
        if len(outs) == 1:
            return outs[0]
        return self._merge_chunks(outs, chunks, images.device)

    @staticmethod
    def _merge_chunks(outs: list[EncoderOutput], chunks: list[list[int]], device) -> EncoderOutput:
        """Per-chunk outputs -> one output in the window's view order."""
        order = torch.tensor([v for idx in chunks for v in idx], device=device).argsort()
        merge = lambda dicts: {k: cat_views([d[k] for d in dicts], order) for k in dicts[0]}
        poses = [o.camera_pose for o in outs]
        camera_pose = merge([{k: p[k] for k in ("extrinsic_c2w", "extrinsic_w2c", "intrinsic")} for p in poses])
        camera_pose["encodings"] = [cat_views([p["encodings"][j] for p in poses], order)
                                    for j in range(len(poses[0]["encodings"]))]
        depth = merge([o.depth for o in outs])
        camera_raw = None if outs[0].camera_raw is None else merge([o.camera_raw for o in outs])
        if outs[0].gaussians is None:
            return EncoderOutput(camera_pose=camera_pose, depth=depth, camera_raw=camera_raw)
        return EncoderOutput(camera_pose=camera_pose, depth=depth,
                             optical_flow=merge([o.optical_flow for o in outs]),
                             gaussians=cat_gaussians([o.gaussians for o in outs]),
                             gaussian_chunk_counts=[o.gaussians.means.shape[1] for o in outs],
                             camera_raw=camera_raw,
                             lifespan_stats=([stat for o in outs for stat in (o.lifespan_stats or [{}])]
                                             if any(o.lifespan_stats for o in outs) else None),
                             lifespan_excess=([r for o in outs for r in (o.lifespan_excess or [])]
                                              if all(o.lifespan_excess for o in outs) else None))

    @torch.no_grad()
    def predict_cameras(
        self, images: Tensor, *, num_cameras: int, temporal_frame: Tensor, timestamps: Tensor | None = None,
    ) -> CameraPoseDict:
        """Pose-free inference with the DA3 geometry branch and camera head only (no motion branch,
        depth/Gaussian heads or KV memory). Callers can use the result as camera conditions.
        With fixed_anchor_pose the cameras are the per-camera mean rig."""
        if self.training:
            raise RuntimeError("predict_cameras is inference-only; call model.eval() first")
        scene = SceneInput(image=self.backbone.normalize(images), num_cameras=num_cameras,
                           timestamps=timestamps, temporal_frame=_frame_offsets(temporal_frame, images))
        device_type = images.device.type
        with torch.autocast(device_type, dtype=self._dtype, enabled=self._dtype != torch.float32):
            layers = self.backbone.aggregator(
                scene.image, cam_token=None, num_cameras=num_cameras,
                temporal_frame=scene.temporal_frame, kv_cache=None,
                timestamps=None if timestamps is None else chunk_local_time(timestamps.float())[0])
        with torch.autocast(device_type, enabled=False):
            return self._predict_camera_poses(scene, layers, _camera_reduction(self))

    @torch.no_grad()
    def encode_chunk(
        self, images: Tensor, *, timestamps: Tensor, num_cameras: int,
        kv_cache: KVCache, appearance_cache: AppearanceKVCache | None,
        temporal_frame: Tensor, input_extrinsics: Tensor | None = None,
        input_intrinsics: Tensor | None = None,
        fixed_extrinsics: Tensor | None = None, fixed_intrinsics: Tensor | None = None,
    ) -> EncoderOutput:
        """Inference-only single chunk with caller-owned bounded memory.

        History is anchor + previous by default, or only previous without a fixed anchor.
        A split motion branch is current-chunk-only. fixed_extrinsics/intrinsics (c2w, pixel K per
        view) replace the camera head (fixed_anchor_pose: the anchor's rig for later chunks)."""
        if self.training:
            raise RuntimeError("encode_chunk is inference-only; call model.eval() first")
        if kv_cache.policy not in ("anchor_previous", "previous") or (appearance_cache is not None
                                                    and appearance_cache.policy != kv_cache.policy):
            raise ValueError("Streaming inference requires matching anchor_previous or previous KV memory")
        if images.shape[0] != 1 or images.shape[1] % num_cameras:
            raise ValueError("Streaming inference needs batch size 1 and camera-major frames")
        if timestamps.shape != images.shape[:2] or not torch.isfinite(timestamps).all():
            raise ValueError("timestamps must be finite and match this chunk's images")
        if (fixed_extrinsics is None) != (fixed_intrinsics is None):
            raise ValueError("Provide both fixed_extrinsics and fixed_intrinsics")
        if fixed_extrinsics is not None and (input_extrinsics is not None or input_intrinsics is not None):
            raise ValueError("Fixed cameras cannot be combined with camera conditions")
        fixed_camera = None if fixed_extrinsics is None else (fixed_extrinsics, fixed_intrinsics)
        return self._encode(images, timestamps, _frame_offsets(temporal_frame, images), True, num_cameras,
                            input_extrinsics, input_intrinsics, kv_cache=kv_cache,
                            appearance_cache=appearance_cache, fixed_camera=fixed_camera)

    def _encode(
        self,
        images: Float[Tensor, "batch view 3 height width"],
        timestamps: Float[Tensor, "batch view"],
        temporal_frame: Float[Tensor, "batch view"],
        run_gaussian_head: bool,
        num_cameras: int,
        input_extrinsics: Float[Tensor, "batch view 4 4"] | None,
        input_intrinsics: Float[Tensor, "batch view 3 3"] | None,
        kv_cache: KVCache | None,
        appearance_cache: AppearanceKVCache | None,
        fixed_camera: tuple[Tensor, Tensor] | None = None,
        return_camera_raw: bool = False,
    ) -> EncoderOutput:
        """One chunk: backbone (autocast in the backbone dtype) then heads (fp32).

        input_extrinsics/intrinsics (c2w, pixels) only condition the backbone camera encoder;
        the returned poses are the camera head's predictions (per-camera mean with
        fixed_anchor_pose, first frame otherwise), or `fixed_camera` when given."""
        scene_input = SceneInput(
            image=self.backbone.normalize(images),
            num_cameras=int(num_cameras),
            timestamps=timestamps,
            input_extrinsics=input_extrinsics,
            input_intrinsics=input_intrinsics,
            temporal_frame=temporal_frame,
        )
        motion_outputs = []
        device_type = scene_input.image.device.type
        with torch.autocast(device_type, enabled=True, dtype=self._dtype):
            layers_tokens = self._run_backbone(scene_input, kv_cache, motion_outputs)
        with torch.autocast(device_type, enabled=False):
            return self._run_heads(scene_input, layers_tokens, run_gaussian_head, appearance_cache, motion_outputs,
                                   fixed_camera=fixed_camera, camera_reduction=_camera_reduction(self),
                                   return_camera_raw=return_camera_raw)
