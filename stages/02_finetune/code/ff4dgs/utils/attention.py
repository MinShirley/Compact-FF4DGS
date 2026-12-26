"""FA4-preferred attention with an SDPA path for ordinary CPU/FP32 calls."""

import torch
from torch.nn import functional as F

from ff4dgs.utils.fa4 import optional_flash_attn_func


def _fa4_compatible(query, key, value, dtype, attn_mask, dropout_p, is_causal, enable_gqa):
    tensors = (query, key, value)
    if attn_mask is not None or dropout_p != 0:
        return False
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(t.ndim != 4 or t.device.type != "cuda" for t in tensors):
        return False
    if any(t.device != query.device or t.shape[0] != query.shape[0] for t in tensors):
        return False
    # The project uses head_dim=64. Keep other shapes on the portable SDPA path.
    if any(t.shape[-1] != query.shape[-1] for t in tensors):
        return False
    if not (8 <= query.shape[-1] <= 128 and query.shape[-1] % 8 == 0):
        return False
    if key.shape[1] != value.shape[1] or key.shape[2] != value.shape[2]:
        return False
    if key.shape[1] == 0 or query.shape[1] % key.shape[1]:
        return False
    if not enable_gqa and query.shape[1] != key.shape[1]:
        return False
    # SDPA uses upper-left causal alignment; FA4 uses bottom-right alignment.
    return not is_causal or query.shape[2] == key.shape[2]


_reported_fa4 = False

def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    backend="auto",
):
    """Consume BHLD tensors without changing weights or the caller's AMP policy.

    ``auto`` and the legacy ``fa4`` name prefer FA4 when installed and compatible.
    ``sdpa`` explicitly preserves PyTorch attention. Masked/dropout attention,
    CPU and full-FP32 execution use SDPA. Actual FA4 execution errors propagate.
    """
    if backend not in {"auto", "fa4", "sdpa"}:
        raise ValueError("attention backend must be 'auto', 'fa4' or 'sdpa'")
    dtype = (
        torch.get_autocast_dtype(query.device.type)
        if torch.is_autocast_enabled(query.device.type)
        else query.dtype
    )
    implementation = None
    if backend != "sdpa" and _fa4_compatible(
        query, key, value, dtype, attn_mask, dropout_p, is_causal, enable_gqa
    ):
        implementation = optional_flash_attn_func()
    if implementation is not None:
        global _reported_fa4
        with torch.autocast(device_type=query.device.type, enabled=False):
            q, k, v = (t.to(dtype).transpose(1, 2) for t in (query, key, value))
            q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
            result = implementation(q, k, v, causal=is_causal, softmax_scale=scale)
            if isinstance(result, tuple):
                result = result[0]
            if not _reported_fa4:
                print(f"Attention backend: FA4 CuTe active (dtype={dtype}, head_dim={query.shape[-1]})", flush=True)
                _reported_fa4 = True
            return result.transpose(1, 2)
    options = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
    if not enable_gqa:
        return F.scaled_dot_product_attention(query, key, value, **options)
    try:
        return F.scaled_dot_product_attention(query, key, value, enable_gqa=True, **options)
    except TypeError:  # Older PyTorch releases without enable_gqa.
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
        return F.scaled_dot_product_attention(query, key, value, **options)
