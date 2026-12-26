"""FineSplat Stage-1 appearance tower, extended to multi-view video.

Maps ray-encoded images to per-Gaussian appearance parameters on a (stride x stride) pixel
grid. It does not predict positions: those come from the geometry branch.

Attention schedule (views are camera-major: [cam0_t0, cam0_t1, ..., cam1_t0, ...]):
  stage 1  per view.
  stage 2  cameras of the same timestamp attend to each other; no attention across time.
  stage 3  all cameras and all times jointly, with frame-index temporal RoPE
           inserted as it enters the stage.

Streaming chunks (AppearanceKVCache): chunks split the window in time, so stages 1 and 2 and the
per-view stage-3 blocks never mix chunks. Only the stage-3 PRoPE blocks do: with a cache, a
chunk's tokens attend to their own keys/values and to the PRoPE-transformed keys/values of the
earlier chunks (block-causal attention, gradients kept), as in the DA3 backbone cache.

Module names match the FineSplat checkpoint so its weights load directly. The output layer
(`gaussian_decoder`) is either FineSplat's own bias-free head (`pretrained_output`, loaded from the
checkpoint; 23 channels per Gaussian) or a new layer trained from scratch.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from ff4dgs.model.backbone.kv_cache import CHUNK_CACHE_POLICIES
from ff4dgs.utils.temporal import temporal_rope_coeffs, temporal_rope_layout, temporal_rope_num_freqs
from ff4dgs.model.heads.appearance.finesplat.camera_utils import compute_plucmap, invert_SE3
from ff4dgs.model.heads.appearance.finesplat.dpt_head import DPTHead
from ff4dgs.model.heads.appearance.finesplat.prope_custom import PropeDotProductAttention
from ff4dgs.model.heads.appearance.finesplat.transformer import TransformerBlock


@dataclass
class AppearanceTowerCfg:
    dim1: int = 256
    dim2: int = 512
    dim3: int = 1024
    patch_size: int = 4
    gaussians_per_patch: int = 4
    num_register_tokens: int = 4
    head_dim: int = 64
    inter_multi: int = 4
    qk_norm: bool = True
    stage1_nlayer: int = 2
    stage2_nlayer: int = 4
    stage3_nlayer: int = 8
    use_checkpoint: bool = True
    # Compile only the pure temporal Q/K rotation; attention and cache writes stay eager.
    compile_temporal_rope: bool = False
    # Attention kernel preference for the tower's SDPA calls (same maths and dtype; only the CUDA
    # kernel changes). cuDNN attention first, then flash, mem-efficient and math as fallbacks.
    # Scoped to the tower; other modules keep PyTorch's default choice.
    prefer_cudnn_attention: bool = True
    # FineSplat Stage-1 checkpoint (.pt with an "ema" state dict) to initialise from, or None.
    pretrained: str | None = None
    # FineSplat's own output head: bias-free Linear with its [depth|offset|SH|scale|rot|opacity]
    # layout, loaded from `pretrained` too (set by GaussianHead for parameterization "finesplat").
    pretrained_output: bool = False
    # "none": cameras are used as given (DA3 gauge). "finesplat": FineSplat scene normalisation.
    camera_normalization: str = "none"
    # Initial activations of the new output layer.
    init_opacity: float = 0.9
    init_scale_fraction: float = 0.2   # position of the scale sigmoid at init
    # >0: extra zero-initialised output head with this many view-dependent opacity SH coefficients
    # per Gaussian, appended after the main channels (set by GaussianHead for use_opacity_sh).
    opacity_sh_dim: int = 0


class AppearanceKVCache:
    """PRoPE-transformed keys/values of earlier chunks, per stage-3 block index.

    Create a new one for every encoder forward. The tower appends to it outside activation
    checkpointing, so a recomputation in backward never appends twice. With write=False the
    cache is only read (a chunk that should not be remembered).

    policy "all": every earlier chunk is kept (a chunk attends to all earlier chunks and itself).
    policy "anchor_previous": the first chunk (anchor) is kept for the whole window, plus only the
    most recent other chunk. A chunk attends to anchor + previous + itself; after it, the cache
    holds anchor + that chunk. The anchor is stored once (for the second chunk the anchor is also
    the previous chunk). Stored keys are never transformed again.
    policy "previous": only the most recent chunk is kept; there is no fixed anchor.
    policy "anchor": only the first chunk is kept.
    policy "none": no chunk is retained.
    """

    def __init__(self, write: bool = True, policy: str = "all") -> None:
        if policy not in CHUNK_CACHE_POLICIES:
            raise ValueError(f"chunk cache policy must be one of {CHUNK_CACHE_POLICIES}, got {policy!r}")
        self.kv: dict[int, tuple[Tensor, Tensor]] = {}
        self.sizes: dict[int, list[int]] = {}   # tokens of each kept chunk, in the order of self.kv
        self.num_chunks = 0
        self.write = write
        self.policy = policy

    @property
    def empty(self) -> bool:
        return self.num_chunks == 0 or self.policy == "none"

    def append(self, idx: int, k: Tensor, v: Tensor) -> None:
        """Publish the keys/values of the chunk that has just been run for block idx."""
        sizes = self.sizes.get(idx, [])
        if self.policy == "none" or (self.policy == "anchor" and sizes):
            return
        if self.policy == "previous":
            self.kv[idx] = (k, v)
            self.sizes[idx] = [k.shape[2]]
            return
        if sizes:
            cached_k, cached_v = self.kv[idx]
            if self.policy == "anchor_previous" and len(sizes) == 2:
                # Drop the previous chunk: anchor + new chunk remain.
                cached_k, cached_v, sizes = cached_k[:, :, :sizes[0]], cached_v[:, :, :sizes[0]], sizes[:1]
            k, v = torch.cat([cached_k, k], dim=2), torch.cat([cached_v, v], dim=2)
        self.kv[idx] = (k, v)
        self.sizes[idx] = sizes + [k.shape[2] - sum(sizes)]


def normalize_cameras(c2w: Float[Tensor, "batch view 4 4"]) -> Float[Tensor, "batch view 4 4"]:
    """FineSplat scene normalisation: express poses in the average camera frame and scale
    translations so the farthest camera coordinate is 1."""
    position = c2w[:, :, :3, 3].mean(dim=1)
    forward = F.normalize(c2w[:, :, :3, 2].mean(dim=1), dim=-1)
    down = c2w[:, :, :3, 1].mean(dim=1)
    down = F.normalize(down - (down * forward).sum(dim=-1, keepdim=True) * forward, dim=-1)
    right = torch.cross(down, forward, dim=-1)

    frame = torch.eye(4, dtype=c2w.dtype, device=c2w.device).repeat(c2w.shape[0], 1, 1)
    frame[:, :3, 0], frame[:, :3, 1], frame[:, :3, 2], frame[:, :3, 3] = right, down, forward, position
    c2w = torch.linalg.inv(frame).unsqueeze(1) @ c2w

    extent = c2w[:, :, :3, 3].abs().amax(dim=(1, 2)).clamp_min(1e-6)
    out = c2w.clone()
    out[:, :, :3, 3] = c2w[:, :, :3, 3] / extent[:, None, None]
    return out


class AppearanceTower(nn.Module):
    def __init__(self, cfg: AppearanceTowerCfg, out_dim: int) -> None:
        """out_dim: raw channels per Gaussian."""
        super().__init__()
        self.cfg = cfg
        self.out_dim = out_dim
        self.gaussian_side = int(round(cfg.gaussians_per_patch ** 0.5))
        assert self.gaussian_side ** 2 == cfg.gaussians_per_patch
        assert cfg.patch_size % self.gaussian_side == 0
        self.stride = cfg.patch_size // self.gaussian_side

        def stage(dim: int, nlayer: int) -> nn.ModuleList:
            return nn.ModuleList([
                TransformerBlock(dim, False, cfg.head_dim, cfg.inter_multi, cfg.qk_norm) for _ in range(nlayer)
            ])

        in_channels = 12  # ray origin, ray direction, origin x direction, RGB
        self.image_tokenizer = nn.Sequential(
            Rearrange("b v c (hh ph) (ww pw) -> b (v hh ww) (ph pw c)", ph=cfg.patch_size, pw=cfg.patch_size),
            nn.Linear(in_channels * cfg.patch_size ** 2, cfg.dim1, bias=False),
            nn.LayerNorm(cfg.dim1, bias=False),
        )
        self.register_token_init = nn.Parameter(torch.randn(1, 1, cfg.num_register_tokens, cfg.dim1) * 0.02)
        self.stage1 = stage(cfg.dim1, cfg.stage1_nlayer)
        self.stage2 = stage(cfg.dim2, cfg.stage2_nlayer)
        self.stage3 = stage(cfg.dim3, cfg.stage3_nlayer)
        self.merge_block1 = nn.Conv2d(cfg.dim1, cfg.dim2, kernel_size=2, stride=2, groups=cfg.dim1)
        self.resize_block1 = nn.Linear(cfg.dim1, cfg.dim2)
        self.merge_block2 = nn.Conv2d(cfg.dim2, cfg.dim3, kernel_size=2, stride=2, groups=cfg.dim2)
        self.resize_block2 = nn.Linear(cfg.dim2, cfg.dim3)
        self.dpt_head = DPTHead(
            dim_in=[cfg.dim1, cfg.dim2, cfg.dim3], features=cfg.dim3, out_channels=[cfg.dim1, cfg.dim2, cfg.dim3],
        )
        self.gaussian_decoder = nn.Sequential(
            nn.LayerNorm(cfg.dim3, bias=False),
            nn.Linear(cfg.dim3, cfg.gaussians_per_patch * out_dim, bias=not cfg.pretrained_output),
        )
        self.opacity_sh_decoder = None
        if cfg.opacity_sh_dim > 0:
            # Starts at exactly zero, so a model loaded without it renders unchanged.
            self.opacity_sh_decoder = nn.Sequential(
                nn.LayerNorm(cfg.dim3, bias=False),
                nn.Linear(cfg.dim3, cfg.gaussians_per_patch * cfg.opacity_sh_dim),
            )
            nn.init.zeros_(self.opacity_sh_decoder[1].weight)
            nn.init.zeros_(self.opacity_sh_decoder[1].bias)
        # PRoPE attention kernels hold no parameters, only buffers for one token grid.
        self._attention_cache: dict[tuple, PropeDotProductAttention] = {}

        if cfg.pretrained is not None:
            self.load_finesplat(cfg.pretrained)

    def init_output_bias(self, bias_per_gaussian: Tensor) -> None:
        """Start the new output layer near zero weight with the given per-Gaussian raw bias."""
        if self.cfg.pretrained_output:
            raise RuntimeError("the pretrained FineSplat output head must not be reinitialised")
        linear = self.gaussian_decoder[1]
        nn.init.normal_(linear.weight, std=1e-3)
        with torch.no_grad():
            linear.bias.copy_(bias_per_gaussian.repeat(self.cfg.gaussians_per_patch))

    def load_finesplat(self, path: str) -> None:
        """Load the tower from a FineSplat Stage-1 checkpoint ("ema" state dict); the output layer
        too when cfg.pretrained_output (then every tensor must be present with its shape)."""
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        state = state.get("ema", state)
        expected = self.state_dict()
        own = {k for k in expected if (self.cfg.pretrained_output or not k.startswith("gaussian_decoder."))
               and not k.startswith("opacity_sh_decoder.")}
        missing = sorted(own - state.keys())
        if missing:
            raise KeyError(f"{path} lacks tower weights: {missing[:5]} ({len(missing)} keys)")
        mismatched = [f"{k}: {tuple(state[k].shape)} vs {tuple(expected[k].shape)}"
                      for k in sorted(own) if state[k].shape != expected[k].shape]
        if mismatched:
            raise ValueError(f"{path} shape mismatch: {mismatched[:5]}")
        self.load_state_dict({k: state[k] for k in own},
                             strict=self.cfg.pretrained_output and self.opacity_sh_decoder is None)
        print(f"FineSplat appearance: loaded {len(own)} pretrained tensors from {path}; gaussian_decoder "
              f"{'pretrained' if self.cfg.pretrained_output else 'newly initialized'}", flush=True)

    def zero_output_channels(self, channels) -> None:
        """Zero the output-layer rows of the given per-Gaussian channels for every sub-Gaussian
        (rows g * out_dim + channel, the (ph pw d) layout of `decode`)."""
        linear = self.gaussian_decoder[1]
        with torch.no_grad():
            weight = linear.weight.view(self.cfg.gaussians_per_patch, -1, linear.in_features)
            weight[:, channels] = 0
            if linear.bias is not None:
                linear.bias.view(self.cfg.gaussians_per_patch, -1)[:, channels] = 0

    def _attention(self, h: int, w: int, downsample: int, num_special: int, device) -> PropeDotProductAttention:
        key = (h, w, downsample, num_special, str(device))
        if key not in self._attention_cache:
            grid = self.cfg.patch_size * downsample
            self._attention_cache[key] = PropeDotProductAttention(
                head_dim=self.cfg.head_dim, patches_x=w // grid, patches_y=h // grid,
                image_width=w, image_height=h, num_register_tokens=num_special,
            ).to(device)
        return self._attention_cache[key]

    _SDPA_PRIORITY = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                      SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def _run(self, fn, x: Tensor, *args):
        """Call fn(x, *args) with the tower's attention-kernel preference, under activation
        checkpointing in training. The preference is entered inside the checkpointed function, so the
        recomputation in backward uses the same kernel as the forward."""
        def call(*a):
            ctx = (sdpa_kernel(self._SDPA_PRIORITY, set_priority=True)
                   if self.cfg.prefer_cudnn_attention and a[0].is_cuda else nullcontext())
            with ctx:
                return fn(*a)
        if self.cfg.use_checkpoint and self.training:
            return checkpoint(call, x, *args, use_reentrant=False)
        return call(x, *args)

    def _block(self, block: nn.Module, x: Tensor, prope: bool, stage: int, info: dict | None) -> Tensor:
        return self._run(block, x, prope, stage, info)

    def _cached_block(self, block: nn.Module, x: Tensor, info: dict, cache: AppearanceKVCache, idx: int) -> Tensor:
        """Stage-3 PRoPE block that also attends to the cached keys/values of earlier chunks.
        The block only returns this chunk's keys/values; they are appended here, outside the
        checkpointed function, so recomputation in backward has no side effect on the cache."""
        cached_k, cached_v = cache.kv.get(idx, (None, None))
        x, k, v = self._run(block.forward_with_kv_cache, x, info, cached_k, cached_v)
        if cache.write:
            cache.append(idx, k, v)
        return x

    def forward(
        self,
        images: Float[Tensor, "batch view 3 height width"],
        c2w: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        num_cameras: int,
        temporal_frame: Float[Tensor, "batch view"],
        kv_cache: AppearanceKVCache | None = None,
    ) -> Float[Tensor, "batch view channels grid_h grid_w"]:
        """Return raw appearance parameters on the (height/stride, width/stride) grid.

        images are in [0, 1]; intrinsics are in pixels of `images`. Cameras condition the
        tower (ray map, PRoPE) and stay differentiable: gradients reach the predicted poses/K. With kv_cache, this call is one time
        chunk of a window: stage 3 also attends to the earlier chunks in the cache and this
        chunk is appended. All chunks must share one world frame and unit for c2w.

        temporal_frame: source frame index minus a fixed sequence anchor (fp32, the same anchor for
        every chunk); stage 3 rotates q/k by it (temporal RoPE over the whole head_dim).
        """
        h, w = images.shape[-2:]
        multiple = self.cfg.patch_size * 4
        pad_h, pad_w = (-h) % multiple, (-w) % multiple
        if pad_h or pad_w:
            # DA3 uses a 14-pixel grid, while FineSplat merges 4-pixel patches twice.
            # Pad only bottom/right: original pixels and pixel-space intrinsics do not move.
            b, v, c = images.shape[:3]
            images = F.pad(images.reshape(b * v, c, h, w), (0, pad_w, 0, pad_h), mode="replicate")
            images = images.reshape(b, v, c, h + pad_h, w + pad_w)
        tokens = self.encode(images, c2w, intrinsics, num_cameras, temporal_frame, kv_cache)
        raw = self.decode(tokens, images.shape[-2:])
        # Match the depth sampling grid (offset=stride//2), including arbitrary image sizes.
        offset = self.stride // 2
        gh, gw = len(range(offset, h, self.stride)), len(range(offset, w, self.stride))
        return raw[..., :gh, :gw]

    def encode(self, images, c2w, intrinsics, num_cameras, temporal_frame: Float[Tensor, "batch view"],
               kv_cache: AppearanceKVCache | None = None) -> Float[Tensor, "batch view tokens dim"]:
        """Fused per-patch tokens, one per (patch_size x patch_size) pixels."""
        cfg = self.cfg
        if kv_cache is not None:
            # FineSplat normalisation re-frames each call (chunk) on its own cameras, which would
            # put cached and current keys in different frames.
            assert cfg.camera_normalization == "none", "KV cache needs one camera frame for all chunks"
        b, v, _, h, w = images.shape
        assert h % (cfg.patch_size * 4) == 0 and w % (cfg.patch_size * 4) == 0, "image size must be a multiple of 16"
        c, f = num_cameras, v // num_cameras
        assert c * f == v
        nreg = cfg.num_register_tokens

        with torch.autocast(device_type=images.device.type, enabled=False):
            c2w = c2w.float()
            if cfg.camera_normalization == "finesplat":
                c2w = normalize_cameras(c2w)
            else:
                assert cfg.camera_normalization == "none", cfg.camera_normalization
            intrinsics = intrinsics.float()
            fxfycxcy = torch.stack(
                [intrinsics[..., 0, 0], intrinsics[..., 1, 1], intrinsics[..., 0, 2], intrinsics[..., 1, 2]], dim=-1)
            ray_o, ray_d = compute_plucmap(fxfycxcy, c2w, h, w)
            raymap = torch.cat([ray_o, ray_d, torch.cross(ray_o, ray_d, dim=2), images.float() * 2.0 - 1.0], dim=2)
            w2c = invert_SE3(c2w)

        # Stage 1: each view on its own.
        x = self.image_tokenizer(raymap)
        x = rearrange(x, "b (v l) d -> (b v) l d", v=v)
        x = torch.cat([self.register_token_init.expand(b * v, 1, -1, -1).flatten(0, 1), x], dim=1)
        for block in self.stage1:
            x = self._block(block, x, False, 1, None)
        s1_tokens = x[:, nreg:]
        x = self._downsample(x, self.merge_block1, self.resize_block1, h // cfg.patch_size, w // cfg.patch_size)

        # Stage 2: cameras sharing a timestamp form a group.
        by_time = lambda t: rearrange(t, "b (c f) ... -> (b f) c ...", c=c, f=f)
        info = {"w2c": by_time(w2c), "Ks": by_time(intrinsics), "attn2": self._attention(h, w, 2, nreg, x.device)}
        x = rearrange(x, "(b c f) l d -> (b f c) l d", b=b, c=c, f=f)
        for i, block in enumerate(self.stage2):
            if i % 2 == 0:
                x = self._block(block, x, False, 2, info)
            else:
                x = rearrange(x, "(bf c) l d -> bf (c l) d", c=c)
                x = self._block(block, x, True, 2, info)
                x = rearrange(x, "bf (c l) d -> (bf c) l d", c=c)
        x = rearrange(x, "(b f c) l d -> (b c f) l d", b=b, c=c, f=f)
        s2_tokens = x[:, nreg:]
        x = self._downsample(x, self.merge_block2, self.resize_block2, h // (cfg.patch_size * 2), w // (cfg.patch_size * 2))

        # Stage 3: every view of every time. The PRoPE blocks rotate q/k by the frame index (whole
        # head_dim, planes that commute with PRoPE); no time token.
        num_special = nreg
        assert temporal_frame is not None and temporal_frame.shape == (b, v), "temporal_frame [B, V] required"
        with torch.autocast(device_type=x.device.type, enabled=False):
            time_cs = (
                *temporal_rope_coeffs(temporal_frame.detach().float(), x.shape[1],
                                      temporal_rope_num_freqs("prope", cfg.head_dim)),
                temporal_rope_layout("prope", cfg.head_dim, x.device, compile_rope=cfg.compile_temporal_rope),
            )
        info = {"w2c": w2c, "Ks": intrinsics, "attn3": self._attention(h, w, 4, num_special, x.device),
                "time_cs": time_cs}
        for i, block in enumerate(self.stage3):
            if i % 2 == 0:
                x = self._block(block, x, False, 3, info)
            else:
                x = rearrange(x, "(b v) l d -> b (v l) d", v=v)
                if kv_cache is None:
                    x = self._block(block, x, True, 3, info)
                else:
                    x = self._cached_block(block, x, info, kv_cache, i)
                x = rearrange(x, "b (v l) d -> (b v) l d", v=v)
        if kv_cache is not None and kv_cache.write:
            kv_cache.num_chunks += 1
        s3_tokens = x[:, num_special:]

        tokens = self.dpt_head([s1_tokens, s2_tokens, s3_tokens], [h, w], cfg.patch_size)
        return rearrange(tokens, "(b v) l d -> b v l d", v=v)

    def decode(self, tokens: Float[Tensor, "batch view tokens dim"], image_size) -> Tensor:
        h, w = image_size
        unfold = lambda raw: rearrange(
            raw, "b v (hh ww) (ph pw d) -> b v d (hh ph) (ww pw)",
            hh=h // self.cfg.patch_size, ww=w // self.cfg.patch_size, ph=self.gaussian_side, pw=self.gaussian_side,
        )
        out = unfold(self.gaussian_decoder(tokens))
        if self.opacity_sh_decoder is not None:   # [main channels | opacity SH]
            out = torch.cat([out, unfold(self.opacity_sh_decoder(tokens))], dim=2)
        return out

    def _downsample(self, x: Tensor, merge: nn.Conv2d, resize: nn.Linear, hh: int, ww: int) -> Tensor:
        """Halve the patch grid (2x2 merge) and widen register and patch tokens to the next stage."""
        nreg = self.cfg.num_register_tokens
        registers = resize(x[:, :nreg])
        # contiguous NCHW: the token->grid view is NHWC-strided, for which cuDNN picks a slow
        # depthwise weight-gradient kernel. Same maths; on CUDA the other kernel differs by rounding.
        patches = rearrange(x[:, nreg:], "n (hh ww) d -> n d hh ww", hh=hh, ww=ww).contiguous()
        patches = rearrange(merge(patches), "n d hh ww -> n (hh ww) d")
        return torch.cat([registers, patches], dim=1)
