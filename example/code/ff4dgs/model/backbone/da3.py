"""Depth Anything 3 backbone for NoPo4D.

TemporalVisionTransformer extends the DA3 ViT (DinoVisionTransformer) with the NoPo4D time token
(geometry and/or motion pass), optional frame-index RoPE in geometry global attention and the
split/tied motion pass that forks from the geometry tokens at a given block.

BackboneDA3 loads the pretrained DA3 model and exposes its sub-modules
(ViT, camera encoder/decoder, DPT depth head) through the Backbone interface.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal

import torch
from ff4dgs.vendor.depth_anything_3.api import DepthAnything3
from ff4dgs.vendor.depth_anything_3.model.dinov2.layers.block import Block
from ff4dgs.vendor.depth_anything_3.model.dinov2.vision_transformer import DinoVisionTransformer
from ff4dgs.vendor.depth_anything_3.model.reference_view_selector import (
    reorder_by_reference,
    restore_original_order,
    select_reference_view,
)
from ff4dgs.vendor.depth_anything_3.utils.constants import THRESH_FOR_REF_SELECTION
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ff4dgs.model.encoder.types import DepthDict
from ff4dgs.paths import resolve_pretrained
from ff4dgs.utils.temporal import (sinusoidal_time_encoding, temporal_rope_coeffs, temporal_rope_layout,
                                 temporal_rope_num_freqs)
from ff4dgs.model.backbone.config import BackboneCfg
from ff4dgs.model.backbone.kv_cache import KVCache, global_block_with_cache
from ff4dgs.model.backbone.types import Backbone, LayerTokens


@dataclass
class BackboneDA3Cfg(BackboneCfg):
    name: Literal["da3"] = "da3"
    backbone_checkpoint_name: str = "da3-large-1.1"
    # Frame-index temporal RoPE in the DA3 geometry global attention. false: no frame RoPE (as in
    # DA3/NoPo4D); the time tokens and the appearance tower are unaffected.
    frame_rope: bool = True
    # NoPo4D sinusoidal time token (chunk-local [0, 1] time) in the geometry tokens, inserted at
    # alt_start (block 8) as NoPo4D was pretrained. Default false: saved configs without the key.
    time_token: bool = False
    intermediate_layer_idx: list[int] = field(default_factory=lambda: [11, 15, 19, 23])
    # Reference view for the global frame when no cameras are given. DA3 default picks one
    # ("saddle_balanced"); "first" makes view 0 the reference, as camera conditioning does.
    ref_view_strategy: str = "saddle_balanced"
    # Sync-free RoPE uses a host-known coordinate bound; False restores upstream.
    rope_sync_free: bool = True
    # Regional compilation is opt-in; preserves FP32 parameters/state_dict keys.
    compile_rope: bool = False
    compile_mlp: bool = False
    checkpoint_blocks: bool = False
    # Storage dtype of the DA3 aggregator parameters. "fp32" (default): fp32 master weights, bf16
    # autocast forward. "bf16": parameters cast to bf16 before checkpoint loading; AdamW updates
    # smaller than bf16 resolution round away (at LR 2.5e-7 the DA3 blocks barely change).
    param_dtype: Literal["fp32", "bf16"] = "fp32"
    input_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    input_std:  tuple[float, float, float] = (0.229, 0.224, 0.225)


class TemporalVisionTransformer(DinoVisionTransformer):
    """Optional frame RoPE in geometry global attention; NoPo4D time token in geometry and/or the
    split motion branch (inserted at alt_start / the split block)."""

    @classmethod
    def from_vit(cls, vit: DinoVisionTransformer) -> "TemporalVisionTransformer":
        """Upgrade a DinoVisionTransformer in-place to support temporal timestamp encoding."""
        vit.__class__ = cls
        return vit

    def _insert_time_tokens(self, x: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        B, S, N, C = x.shape
        time_tokens = sinusoidal_time_encoding(timestamps, self.embed_dim).view(B, S, 1, C)
        insert_idx = 1 + (self.num_register_tokens if self.register_tokens is not None else 0)
        return torch.cat([x[:, :, :insert_idx], time_tokens, x[:, :, insert_idx:]], dim=2)

    def _prepare_rope(self, B, S, H, W, device, has_time_token=False):
        pos = pos_nodiff = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=device)
            pos = rearrange(pos, "(b s) n c -> b s n c", b=B)
            pos_nodiff = torch.zeros_like(pos)
            pretrain_special = self.patch_start_idx + self.num_register_tokens
            if pretrain_special > 0:
                pos = pos + pretrain_special
                pos_nodiff = pos_nodiff + pretrain_special
            n_special = pretrain_special + (1 if has_time_token else 0)
            if n_special > 0:
                zeros = torch.zeros(B, S, n_special, 2, device=device, dtype=pos.dtype)
                pos = torch.cat([zeros, pos], dim=2)
                pos_nodiff = torch.cat([torch.zeros_like(zeros), pos_nodiff], dim=2)
        return pos, pos_nodiff

    def _strip_time_token(self, x: torch.Tensor) -> torch.Tensor:
        insert_idx = 1 + (self.num_register_tokens if self.register_tokens is not None else 0)
        return torch.cat([x[:, :, :insert_idx], x[:, :, insert_idx + 1 :]], dim=2)

    def _maybe_select_reference_view(
        self,
        x: torch.Tensor,
        local_x: torch.Tensor,
        kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if (
            self.alt_start == -1
            or x.shape[1] < THRESH_FOR_REF_SELECTION
            or kwargs.get("cam_token", None) is not None
            or kwargs.get("kv_cache", None) is not None  # chunks keep their order; reference = first view
        ):
            return x, local_x, None
        strategy = kwargs.get("ref_view_strategy", "saddle_balanced")
        b_idx = select_reference_view(x, strategy=strategy)
        return reorder_by_reference(x, b_idx), reorder_by_reference(local_x, b_idx), b_idx

    def _run_attention_block(self, x, blk, i, g_pos, l_pos, cache, kwargs, rope_seq_len,
                             temporal_rope=None):
        """Execute one block; returns (tokens, is_local). Global blocks read/write `cache` if given."""
        global_attention = self.alt_start != -1 and i >= self.alt_start and i % 2 == 1
        if global_attention and cache is not None:
            s, n = x.shape[1:3]
            gp = None if g_pos is None else rearrange(g_pos, "b s n c -> b (s n) c")
            x = global_block_with_cache(
                blk, rearrange(x, "b s n c -> b (s n) c"), gp, cache, i,
                write=kwargs.get("kv_cache_write", True), rope_seq_len=rope_seq_len,
                checkpoint_blocks=getattr(self, "_ff4dgs_checkpoint_blocks", False) and self.training,
                temporal_rope=temporal_rope,
            )
            return rearrange(x, "b (s n) c -> b s n c", s=s, n=n), False
        if global_attention and temporal_rope is not None:
            # Explicit global path with frame RoPE (kept out of local attention); without frame
            # positions the vendor path below runs unchanged.
            s, n = x.shape[1:3]
            gp = None if g_pos is None else rearrange(g_pos, "b s n c -> b (s n) c")
            flat = rearrange(x, "b s n c -> b (s n) c")
            block_kwargs = dict(pos=gp, attn_mask=kwargs.get("attn_mask"),
                                rope_seq_len=rope_seq_len, temporal_rope=temporal_rope)
            if self.training and getattr(self, "_ff4dgs_checkpoint_blocks", False) and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                flat = checkpoint(blk, flat, use_reentrant=False, **block_kwargs)
            else:
                flat = blk(flat, **block_kwargs)
            return rearrange(flat, "b (s n) c -> b s n c", s=s, n=n), False
        x = self.process_attention(
            x, blk, "global" if global_attention else "local",
            pos=g_pos if global_attention else l_pos, rope_seq_len=rope_seq_len,
            **({"attn_mask": kwargs.get("attn_mask")} if global_attention else {}),
        )
        return x, not global_attention

    def _get_intermediate_layers_not_chunked(self, x, n=1, export_feat_layers=[], **kwargs):
        B, S, _, H, W = x.shape
        temporal_frame = kwargs.get("temporal_frame")
        if temporal_frame is not None:
            if temporal_frame.shape != (B, S) or temporal_frame.dtype != torch.float32 or temporal_frame.device != x.device:
                raise ValueError("temporal_frame must be FP32 [batch, view] frame offsets on the image device")
        kv_cache: KVCache | None = kwargs.get("kv_cache")
        x = self.prepare_tokens_with_masks(x)
        output, aux_output = [], []
        total_block_len = len(self.blocks)
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        pos, pos_nodiff = self._prepare_rope(B, S, H, W, x.device, has_time_token=False)
        rope_seq_len = None
        if getattr(self, "_ff4dgs_rope_sync_free", True):
            rope_seq_len = max(H // self.patch_size, W // self.patch_size) + self.patch_start_idx + self.num_register_tokens
        local_x = x
        b_idx = None
        motion_blocks = kwargs.get("motion_blocks")
        motion_start = kwargs.get("motion_start", total_block_len)
        motion_outputs = kwargs.get("motion_outputs")
        motion_x = motion_local_x = None
        # NoPo4D time token (chunk-local time) of the motion pass: inserted where it forks, unless
        # the geometry tokens already carry one; with a time token the motion blocks use no frame
        # RoPE. The motion pass never reads or writes the cross-chunk cache.
        motion_timestamps = kwargs.get("motion_timestamps")
        motion_has_time = False
        motion_pos = None
        temporal_rope = None
        # NoPo4D time token (chunk-local time) in the geometry tokens, inserted at alt_start.
        timestamps = kwargs.get("timestamps")
        geometry_has_time = False

        for i, blk in enumerate(self.blocks):
            g_pos, l_pos = (None, None) if (i < self.rope_start or self.rope is None) else (pos_nodiff, pos)

            if i == self.alt_start - 1:
                x, local_x, b_idx = self._maybe_select_reference_view(x, local_x, kwargs)
                if temporal_frame is not None and b_idx is not None:
                    temporal_frame = reorder_by_reference(temporal_frame, b_idx)

            if self.alt_start != -1 and i == self.alt_start:
                if kwargs.get("cam_token") is not None:
                    cam_token = kwargs["cam_token"]
                elif kv_cache is not None and kv_cache.num_chunks > 0:
                    # Streaming assigns the reference token only in the first chunk,
                    # even when the history retention policy stores no keys.
                    cam_token = self.camera_token[:, 1:].expand(B, S, -1)
                else:
                    ref = self.camera_token[:, :1].expand(B, -1, -1)
                    src = self.camera_token[:, 1:].expand(B, S - 1, -1)
                    cam_token = torch.cat([ref, src], dim=1)
                x[:, :, 0] = cam_token
                if timestamps is not None:
                    # NoPo4D layout: after the camera token, before block alt_start; special tokens
                    # (camera, registers, time) get RoPE position 0. The cached keys/values of
                    # earlier chunks carry their own time token.
                    ts = timestamps if b_idx is None else reorder_by_reference(timestamps, b_idx)
                    x = self._insert_time_tokens(x, ts.float()).to(x.dtype)
                    local_x = self._insert_time_tokens(local_x, ts.float()).to(local_x.dtype)
                    geometry_has_time = True
                    pos, pos_nodiff = self._prepare_rope(B, S, H, W, x.device, has_time_token=True)
                    g_pos, l_pos = (None, None) if (i < self.rope_start or self.rope is None) else (pos_nodiff, pos)
                if temporal_frame is not None:
                    head_dim = self.embed_dim // blk.attn.num_heads
                    if head_dim % 2:
                        raise ValueError("Temporal RoPE requires an even head dimension")
                    # Standard base-10000 frequencies on the planes of the spatial RoPE; the
                    # entire Q/K head rotates in FP32 (geometry global attention only).
                    temporal_rope = (
                        *temporal_rope_coeffs(temporal_frame, x.shape[2], temporal_rope_num_freqs("da3", head_dim)),
                        temporal_rope_layout("da3", head_dim, x.device,
                                             compile_rope=getattr(self, "_ff4dgs_compile_rope", False)),
                    )

            if motion_blocks is not None and i == motion_start:
                # The motion pass forks here from the (detached) geometry tokens.
                motion_x, motion_local_x = x.detach(), local_x.detach()
                if (kv_cache is not None and kv_cache.num_chunks > 0
                        and kwargs.get("cam_token") is None and i == self.alt_start):
                    # The motion pass has no cache, so it sees this chunk only: give it the
                    # chunk's own reference view instead of the all-"src" layout that geometry
                    # uses when the reference lives in a cached chunk.
                    own = torch.cat([self.camera_token[:, :1].expand(B, -1, -1),
                                     self.camera_token[:, 1:].expand(B, S - 1, -1)], dim=1).to(x.dtype)
                    local_has_token = torch.equal(local_x[:, :, 0], x[:, :, 0])
                    motion_x = motion_x.clone()
                    motion_x[:, :, 0] = own
                    if local_has_token:
                        motion_local_x = motion_local_x.clone()
                        motion_local_x[:, :, 0] = own
                if geometry_has_time:
                    # The fork already carries the geometry time token (same chunk-local time).
                    motion_has_time = True
                    motion_pos = (pos, pos_nodiff)
                elif motion_timestamps is not None:
                    ts = motion_timestamps if b_idx is None else reorder_by_reference(motion_timestamps, b_idx)
                    # fp32 sinusoid of the fp32 time, then back to the branch dtype
                    motion_x = self._insert_time_tokens(motion_x, ts.float()).to(motion_x.dtype)
                    motion_local_x = self._insert_time_tokens(motion_local_x, ts.float()).to(motion_local_x.dtype)
                    motion_has_time = True
                    motion_pos = self._prepare_rope(B, S, H, W, x.device, has_time_token=True)

            x, is_local = self._run_attention_block(
                x, blk, i, g_pos, l_pos, kv_cache, kwargs, rope_seq_len, temporal_rope)
            if is_local:
                local_x = x

            if motion_blocks is not None and i >= motion_start:
                if motion_has_time:
                    m_g_pos, m_l_pos = ((None, None) if (i < self.rope_start or self.rope is None)
                                        else (motion_pos[1], motion_pos[0]))
                    m_rope = None
                else:
                    m_g_pos, m_l_pos, m_rope = g_pos, l_pos, temporal_rope
                motion_x, is_local = self._run_attention_block(
                    motion_x, motion_blocks[i - motion_start], i, m_g_pos, m_l_pos,
                    None, kwargs, rope_seq_len, m_rope,
                )
                if is_local:
                    motion_local_x = motion_x

            if i in blocks_to_take:
                x_out = self._strip_time_token(x) if geometry_has_time else x
                lx_out = self._strip_time_token(local_x) if geometry_has_time else local_x
                out_x = torch.cat([lx_out, x_out], dim=-1) if self.cat_token else x_out
                if b_idx is not None:
                    out_x = restore_original_order(out_x, b_idx)
                output.append((out_x[:, :, 0], out_x))
                if motion_outputs is not None:
                    if i < motion_start:
                        motion_outputs.append((out_x[:, :, 0].detach(), out_x.detach()))
                    else:
                        mx = self._strip_time_token(motion_x) if motion_has_time else motion_x
                        ml = self._strip_time_token(motion_local_x) if motion_has_time else motion_local_x
                        mout = torch.cat([ml, mx], dim=-1) if self.cat_token else mx
                        if b_idx is not None:
                            mout = restore_original_order(mout, b_idx)
                        motion_outputs.append((mout[:, :, 0], mout))
            if i in export_feat_layers:
                aux_output.append(self._strip_time_token(x) if geometry_has_time else x)
        if kv_cache is not None and kwargs.get("kv_cache_write", True):
            kv_cache.num_chunks += 1
        return output, aux_output


class BackboneDA3(Backbone):
    input_mean: Tensor
    input_std: Tensor

    def __init__(self, cfg: BackboneDA3Cfg) -> None:
        super().__init__(cfg)
        model_full = DepthAnything3.from_pretrained(
            resolve_pretrained(f"depth-anything/{cfg.backbone_checkpoint_name.upper()}")
        )
        TemporalVisionTransformer.from_vit(model_full.model.backbone.pretrained)
        from ff4dgs.model.backbone.acceleration import configure_da3_acceleration
        configure_da3_acceleration(
            model_full.model.backbone.pretrained,
            sync_free=cfg.rope_sync_free, compile_rope=cfg.compile_rope, compile_mlp=cfg.compile_mlp,
            checkpoint_blocks=cfg.checkpoint_blocks,
        )
        # The forward runs under autocast (Encoder._encode); param_dtype only sets the storage dtype.
        self._aggregator = model_full.model.backbone
        if cfg.param_dtype == "bf16":
            self._aggregator = self._aggregator.to(torch.bfloat16)
        elif cfg.param_dtype != "fp32":
            raise ValueError(f"Unknown backbone param_dtype: {cfg.param_dtype}")
        self._camera_head = model_full.model.cam_dec
        self._camera_enc = model_full.model.cam_enc
        self._depth_head = model_full.model.head

        # Register input normalization buffers
        self.register_buffer("input_mean", torch.tensor(cfg.input_mean).view(1, 1, -1, 1, 1))
        self.register_buffer("input_std", torch.tensor(cfg.input_std).view(1, 1, -1, 1, 1))

    def normalize(
        self,
        image: Float[Tensor, "batch view 3 height width"],
    ) -> Float[Tensor, "batch view 3 height width"]:
        mean = self.input_mean.to(image)
        std = self.input_std.to(image)
        return (image - mean) / std

    def aggregator(
        self,
        image: Float[Tensor, "batch view 3 height width"],
        cam_token: Float[Tensor, "batch view embed_dim"] | None,
        num_cameras: int,
        kv_cache: KVCache | None = None,
        motion_blocks: torch.nn.ModuleList | None = None,
        motion_start: int = 8,
        motion_outputs: list | None = None,
        temporal_frame: Float[Tensor, "batch view"] | None = None,
        motion_timestamps: Float[Tensor, "batch view"] | None = None,
        timestamps: Float[Tensor, "batch view"] | None = None,
    ) -> list[LayerTokens]:
        """timestamps: chunk-local [0, 1] time for the geometry time token (used iff cfg.time_token)."""
        if getattr(self.cfg, "time_token", False) and timestamps is None:
            raise ValueError("backbone.time_token needs chunk-local timestamps")
        tokens, _ = self._aggregator(
            image,
            cam_token=cam_token,
            export_feat_layers=self.cfg.intermediate_layer_idx,
            num_cameras=num_cameras,
            ref_view_strategy=self.cfg.ref_view_strategy,
            kv_cache=kv_cache,
            motion_blocks=motion_blocks, motion_start=motion_start,
            motion_outputs=motion_outputs,
            temporal_frame=temporal_frame if getattr(self.cfg, "frame_rope", True) else None,
            **({"motion_timestamps": motion_timestamps} if motion_timestamps is not None else {}),
            **({"timestamps": timestamps} if getattr(self.cfg, "time_token", False) else {}),
        )
        if motion_outputs is not None:
            # Match DinoVisionTransformer.get_intermediate_layers exactly: normalize only
            # the global half of concatenated local/global tokens, then remove special tokens.
            vit = self._aggregator.pretrained
            for j, (camera, features) in enumerate(motion_outputs):
                if features.shape[-1] == vit.embed_dim:
                    features = vit.norm(features)
                else:
                    features = torch.cat([features[..., :vit.embed_dim],
                                          vit.norm(features[..., vit.embed_dim:])], dim=-1)
                motion_outputs[j] = (features[..., 1 + vit.num_register_tokens:, :], camera)
        return tokens

    def make_motion_blocks(self, start: int, *, shared: bool = False) -> torch.nn.ModuleList:
        vit = self._aggregator.pretrained
        frozen = vit.alt_start  # DA3-Large: blocks 0-7 are the frozen per-view prefix
        if len(vit.blocks) != 24 or frozen != 8 or not frozen <= start < len(vit.blocks):
            raise ValueError("split motion requires DA3-Large and a split at or after block 8")
        # Blocks 0-7 (plus embeddings/norm/camera and depth heads) stay frozen; geometry blocks
        # 8-23 are trainable. shared: motion reads the geometry tokens, no motion blocks. split:
        # the motion branch is its own copy of blocks start-23 reading the input of block `start`
        # (with start == 8 only the frozen prefix is common to both branches).
        self.requires_grad_(False)
        for block in vit.blocks[frozen:]:
            block.requires_grad_(True)
        if shared:
            return torch.nn.ModuleList()
        return torch.nn.ModuleList([deepcopy(block).requires_grad_(True) for block in vit.blocks[start:]])

    def camera_head(
        self,
        cam_tokens: Float[Tensor, "batch view 1 embed_dim"],
    ) -> Float[Tensor, "batch view 9"]:
        return self._camera_head(cam_tokens)

    def camera_enc(
        self,
        c2w: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        image_size: tuple[int, int],
    ) -> Float[Tensor, "batch view embed_dim"] | None:
        if self._camera_enc is None:
            return None
        return self._camera_enc(c2w, intrinsics, image_size)

    def depth_head(
        self,
        feats: list[LayerTokens],
        image_size: tuple[int, int],
    ) -> DepthDict:
        H, W = image_size
        return self._depth_head(feats=feats, H=H, W=W, patch_start_idx=0)

    @property
    def vit_block(self) -> type:
        return Block
