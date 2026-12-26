from functools import lru_cache
from typing import NamedTuple

import torch
from jaxtyping import Float
from torch import Tensor

_SINUSOIDAL_BASE = 10000.0


class TemporalRoPELayout(NamedTuple):
    idx_a: Tensor
    idx_b: Tensor
    freq: Tensor
    inverse: Tensor
    num_freqs: int
    compile_rope: bool


def temporal_rope_coeffs(frame_positions: Tensor, tokens_per_view: int, num_freqs: int) -> tuple[Tensor, Tensor]:
    """Standard base-10000 RoPE on frame offsets with one sequence-level origin.

    Returns FP32 coefficients [B, 1, V * tokens_per_view, num_freqs].
    No per-chunk normalization or learned frequency scaling is performed.
    """
    if frame_positions.ndim != 2 or tokens_per_view < 1 or num_freqs < 1:
        raise ValueError("Expected [B,V] times and positive token/frequency counts")
    with torch.autocast(device_type=frame_positions.device.type, enabled=False):
        exponent = torch.arange(num_freqs, device=frame_positions.device, dtype=torch.float32) / num_freqs
        inv_freq = _SINUSOIDAL_BASE ** (-exponent)
        angles = frame_positions.float()[..., None] * inv_freq
        # Every patch of a view has the same phase: evaluate trig once per view.
        return (angles.cos().repeat_interleave(tokens_per_view, dim=1).unsqueeze(1),
                angles.sin().repeat_interleave(tokens_per_view, dim=1).unsqueeze(1))


def temporal_rope_layout(kind: str, head_dim: int, device=None,
                         compile_rope: bool = False) -> TemporalRoPELayout:
    """Channel pairs (a, b) and the frequency index of each pair for one attention head.

    The time rotation must act in planes that commute with the position transform already applied
    to q/k; otherwise attention between tokens of different frames depends on absolute position.

    - ``da3``: DA3 2D RoPE. The head is [y half | x half], each half rotates (i, i + quarter).
      Time rotates the same planes, so the phases add. head_dim / 2 frequencies; y plane i uses
      frequency 2i and x plane i frequency 2i + 1, so both axes cover the whole spectrum.
    - ``prope``: FineSplat PRoPE. The head is [4x4 camera blocks | x RoPE | y RoPE]. Camera block
      m is paired with block m + P (same angle for its four channels), which commutes with the
      per-block camera matrix; the RoPE parts rotate their own planes. 5 * head_dim / 16
      frequencies, interleaved [camera, x, y, x, y].
    """
    device = torch.device("cpu" if device is None else device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _cached_temporal_rope_layout(kind, head_dim, device, compile_rope)


@lru_cache(maxsize=32)
def _cached_temporal_rope_layout(kind: str, head_dim: int, device: torch.device,
                                 compile_rope: bool) -> TemporalRoPELayout:
    # Construct and validate indices on CPU once. No reductions, scalar reads or sorts
    # on CUDA tensors are needed when applying this plan to Q/K in each block.
    if head_dim < 2 or head_dim % 2:
        raise ValueError("temporal RoPE requires a positive even head dimension")
    if kind == "da3":
        if head_dim % 4:
            raise ValueError("da3 temporal RoPE layout needs head_dim divisible by 4")
        half, quarter = head_dim // 2, head_dim // 4
        i = torch.arange(quarter)
        a = torch.cat([i, half + i])
        b = a + quarter
        freq = torch.cat([2 * i, 2 * i + 1])
    elif kind == "prope":
        if head_dim % 16:
            raise ValueError("prope temporal RoPE layout needs head_dim divisible by 16")
        pairs, eighth, half = head_dim // 16, head_dim // 8, head_dim // 2
        m = torch.arange(pairs).repeat_interleave(4)           # camera block pair of each channel
        j = torch.arange(4).repeat(pairs)
        i = torch.arange(eighth)                                # RoPE planes of one axis
        a = torch.cat([4 * m + j, half + i, half + 2 * eighth + i])
        b = torch.cat([4 * (m + pairs) + j, half + eighth + i, half + 3 * eighth + i])
        freq = torch.cat([5 * m, 5 * (i // 2) + 1 + 2 * (i % 2), 5 * (i // 2) + 2 + 2 * (i % 2)])
    else:
        raise ValueError(f"Unknown temporal RoPE layout: {kind}")
    assert torch.cat([a, b]).sort().values.equal(torch.arange(head_dim))
    inverse = torch.cat([a, b]).argsort()
    num_freqs = int(freq.max()) + 1
    return TemporalRoPELayout(a.to(device), b.to(device), freq.to(device), inverse.to(device),
                              num_freqs, compile_rope)


def temporal_rope_num_freqs(kind: str, head_dim: int) -> int:
    return 5 * head_dim // 16 if kind == "prope" else head_dim // 2


def _rotate_temporal_rope(x, cos, sin, idx_a, idx_b, freq, inverse):
    """Pure tensor region; the compiled path includes forward and autograd backward."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        a, b = xf.index_select(-1, idx_a), xf.index_select(-1, idx_b)
        c, s = cos.float().index_select(-1, freq), sin.float().index_select(-1, freq)
        rotated = torch.cat((a * c - b * s, a * s + b * c), dim=-1)
        return rotated.index_select(-1, inverse).to(x.dtype)


@lru_cache(maxsize=1)
def _compiled_temporal_rope():
    # Lazy: importing the module and eager experiments never compile anything.
    return torch.compile(_rotate_temporal_rope, dynamic=True, fullgraph=True,
                         options={"compile_threads": 1})


def apply_temporal_rope(x: Tensor, cos: Tensor, sin: Tensor,
                        layout: TemporalRoPELayout | None = None) -> Tensor:
    """Rotate q or k ([B,H,N,D]) by the frame phase of each token.

    ``layout`` (temporal_rope_layout) names the channel pairs and their frequency. Without it the
    trailing 2F channels are rotated in split-half pairs (legacy). Coefficients broadcast over
    heads. The rotation runs in fp32.
    """
    if layout is not None:
        if (cos.shape != sin.shape or 2 * layout.idx_a.numel() != x.shape[-1]
                or layout.num_freqs > cos.shape[-1]):
            raise ValueError("Invalid temporal RoPE layout or coefficient dimensions")
        rotate = _compiled_temporal_rope() if layout.compile_rope else _rotate_temporal_rope
        return rotate(x, cos, sin, layout.idx_a, layout.idx_b, layout.freq, layout.inverse)
    f = cos.shape[-1]
    if f < 1 or 2 * f > x.shape[-1] or cos.shape != sin.shape:
        raise ValueError("Invalid temporal RoPE coefficient dimensions")
    with torch.autocast(device_type=x.device.type, enabled=False):
        tail = x[..., -2 * f:].float()
        a, b = tail.split(f, dim=-1)
        c, s = cos.float(), sin.float()
        rotated = torch.cat((a * c - b * s, a * s + b * c), dim=-1).to(x.dtype)
    return torch.cat((x[..., :-2 * f], rotated), dim=-1)


def sinusoidal_time_encoding(
    timestamps: Float[Tensor, "batch seq"],
    embed_dim: int,
) -> Float[Tensor, "batch_seq 1 embed_dim"]:
    """Encode continuous timestamps into sinusoidal positional embeddings.

    Args:
        timestamps: Per-view time coordinates [B, S], in the caller's time unit.
        embed_dim: Dimensionality of the output embedding. Must be even.

    Returns:
        Encoded time tokens of shape [B*S, 1, embed_dim], ready to be
        inserted into a ViT token sequence.
    """
    B, S = timestamps.shape
    assert embed_dim % 2 == 0, f"embed_dim must be even, got {embed_dim}"

    # Frequency bands: shape [1, 1, embed_dim // 2]
    num_bands = embed_dim // 2
    freq_bands = 1.0 / (
        _SINUSOIDAL_BASE ** (torch.arange(num_bands, dtype=torch.float32, device=timestamps.device) / num_bands)
    )
    freq_bands = freq_bands.to(dtype=timestamps.dtype).unsqueeze(0).unsqueeze(0)

    # Outer product: [B, S, num_bands]
    angles = timestamps.unsqueeze(-1) * freq_bands

    # Concatenate sin and cos halves: [B, S, embed_dim]
    encoding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    # Flatten batch and sequence for token insertion: [B*S, 1, embed_dim]
    return encoding.view(B * S, 1, embed_dim)


def dt_to_cov_t(dt: Tensor, marginal_thresh: float = 0.05) -> Tensor:
    """Convert a temporal extent (dt) into a temporal covariance value."""
    dt_t = torch.as_tensor(dt)
    thresh_t = torch.as_tensor(marginal_thresh, device=dt_t.device, dtype=dt_t.dtype)
    return (dt_t ** 2) / (torch.log(thresh_t) / -0.5)



def compute_marginal_t(t: Tensor, mu_t: Tensor, cov_t: Tensor, cov_t_fwd: Tensor | None = None) -> Tensor:
    """Elementwise Gaussian marginal for the temporal variable. With `cov_t_fwd` (split lifespans)
    `cov_t` is the backward half (t < mu) and `cov_t_fwd` the forward half (t >= mu); a half with
    covariance exactly 0 does not exist (visibility 0 off the centre, 1 at it)."""
    if cov_t_fwd is None:
        return torch.exp(-0.5 * (t - mu_t) ** 2 / cov_t.clamp_min(1e-8))
    d2 = (t - mu_t) ** 2
    cov = torch.where(t >= mu_t, cov_t_fwd, cov_t)
    alive = cov > 0
    w = torch.exp(-0.5 * d2 / torch.where(alive, cov, torch.ones_like(cov)).clamp_min(1e-8))
    return torch.where(alive, w, (d2 == 0).to(w.dtype))


def chunk_local_time(ts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Map one chunk's timestamps [B, V] to [0, 1] (first..last frame of the chunk, as upstream NoPo4D).

    Returns (local [B, V], t0 [B, 1], span [B, 1]); global = t0 + span * local. A chunk with a
    single time keeps span 1.
    """
    t0 = ts.amin(dim=1, keepdim=True)
    span = ts.amax(dim=1, keepdim=True) - t0
    span = torch.where(span > 0, span, torch.ones_like(span))
    return (ts - t0) / span, t0, span



def attach_chunk_time(gaussians, t0: Tensor, span: Tensor):
    """Keep chunk-local Gaussians local and record how a global time maps to their unit."""
    from dataclasses import replace
    if gaussians is None or gaussians.t is None:
        return gaussians
    g = gaussians.t.shape[1]
    dtype = gaussians.t.dtype
    return replace(gaussians, t_origin=t0.to(dtype).expand(-1, g).contiguous(),
                   t_span=span.to(dtype).expand(-1, g).contiguous())
