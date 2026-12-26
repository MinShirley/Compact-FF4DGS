"""KV cache over the global-attention blocks of the DA3 ViT, for chunked (streaming) encoding.

A chunk encoded with a cache attends, in every global block, to its own tokens and to the cached
tokens of the earlier chunks (block-causal attention over chunks); its own keys/values are then
appended. See BackboneDA3.aggregator(kv_cache=...) and Encoder.forward(num_chunks, chunk_kv_cache).
"""
from ff4dgs.utils.attention import scaled_dot_product_attention
import torch
from torch import Tensor

from ff4dgs.vendor.depth_anything_3.model.dinov2.layers.block import Block
from ff4dgs.utils.temporal import apply_temporal_rope

CHUNK_CACHE_POLICIES = ("all", "anchor_previous", "anchor", "previous", "none")


class KVCache:
    """Keys/values of earlier chunks, per global-attention block, for streaming chunks.

    A chunk run with a cache attends, in every global block, to its own tokens and to the cached
    tokens of the earlier chunks; its own keys/values are then appended. Gradients flow through
    the cached tensors (they are not detached). The reference view is the first view of the first
    chunk: later chunks get only "src" camera tokens.
    """

    def __init__(self, policy: str = "all") -> None:
        if policy not in CHUNK_CACHE_POLICIES:
            raise ValueError(f"Unknown chunk cache policy: {policy!r}")
        self.policy = policy
        self.kv: dict[int, tuple[Tensor, Tensor]] = {}
        self.sizes: dict[int, list[int]] = {}
        self.num_chunks = 0

    @property
    def empty(self) -> bool:
        return self.num_chunks == 0 or self.policy == "none"

    def publish(self, idx: int, k: Tensor, v: Tensor, current_tokens: int) -> None:
        """Publish after attention according to the retained history policy.

        Inputs include the history this attention actually read, plus the current
        chunk. Slicing/cat preserve autograd. Eviction removes direct K/V access;
        later chunks can still carry indirect dependencies through their features.
        """
        sizes = self.sizes.get(idx, [])
        if self.policy == "none" or (self.policy == "anchor" and sizes):
            return
        if self.policy == "all":
            next_sizes = [*sizes, current_tokens]
        elif self.policy == "anchor":
            next_sizes = [current_tokens]
        elif self.policy == "previous":
            if k.shape[2] != sum(sizes) + current_tokens:
                raise RuntimeError("previous cache is missing its chunk-size metadata")
            # Copy the current chunk so the evicted history's backing storage is released.
            k, v = k[:, :, -current_tokens:].clone(), v[:, :, -current_tokens:].clone()
            next_sizes = [current_tokens]
        else:
            if k.shape[2] != sum(sizes) + current_tokens:
                raise RuntimeError("anchor_previous cache is missing its chunk-size metadata")
            if len(sizes) > 2:
                raise RuntimeError("anchor_previous cache must contain at most two chunks")
            if not sizes:
                next_sizes = [current_tokens]
            else:
                anchor_tokens = sizes[0]
                next_sizes = [anchor_tokens, current_tokens]
                if len(sizes) == 2:
                    k = torch.cat((k[:, :, :anchor_tokens], k[:, :, -current_tokens:]), dim=2)
                    v = torch.cat((v[:, :, :anchor_tokens], v[:, :, -current_tokens:]), dim=2)
        self.kv[idx] = (k, v)
        self.sizes[idx] = next_sizes


def global_block_with_cache(blk: Block, x: Tensor, pos: Tensor | None, cache: KVCache, idx: int,
                            write: bool, rope_seq_len: int | None = None, checkpoint_blocks: bool = False,
                            temporal_rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
    """Block.forward for x [B, N, C] whose attention also sees cache.kv[idx]. Same maths as
    Block/Attention with drop path 0 (DA3 config), fused attention, no mask."""
    cached_k, cached_v = cache.kv.get(idx, (None, None))
    # Capture cache tensors as explicit inputs. Recompute never reads or writes
    # the live dictionary, which may already contain subsequent chunks.
    args = (blk, x, pos, cached_k, cached_v, rope_seq_len, temporal_rope)
    if checkpoint_blocks and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint
        out, k, v = checkpoint(_global_block_compute, *args, use_reentrant=False)
    else:
        out, k, v = _global_block_compute(*args)
    if write:
        # Publication/eviction happens outside the checkpointed pure computation.
        # Recompute uses the captured cached_k/v inputs, never this live dictionary.
        cache.publish(idx, k, v, x.shape[1])
    return out


def _global_block_compute(blk, x, pos, cached_k, cached_v, rope_seq_len, temporal_rope=None):
    """Pure cached block; returns cache updates for the caller to publish."""
    assert not (blk.training and blk.sample_drop_ratio > 0.0), "drop path not supported with a KV cache"
    attn = blk.attn
    h = blk.norm1(x)
    B, N, C = h.shape
    qkv = attn.qkv(h).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q, k = attn.q_norm(q), attn.k_norm(k)
    if attn.rope is not None and pos is not None:
        q, k = attn.rope(q, pos, seq_len=rope_seq_len), attn.rope(k, pos, seq_len=rope_seq_len)
    if temporal_rope is not None:
        # Only this chunk is rotated. Cached K already contains its own time phase;
        # reapplying current-chunk phases would rotate history twice. V is unchanged.
        q, k = apply_temporal_rope(q, *temporal_rope), apply_temporal_rope(k, *temporal_rope)
    if cached_k is not None:
        k_all = torch.cat([cached_k, k], dim=2)
        v_all = torch.cat([cached_v, v], dim=2)
    else:
        k_all, v_all = k, v
    o = scaled_dot_product_attention(q, k_all, v_all,
                                       dropout_p=attn.attn_drop.p if attn.training else 0.0)
    o = attn.proj_drop(attn.proj(o.transpose(1, 2).reshape(B, N, C)))
    x = x + blk.ls1(o)
    return x + blk.ls2(blk.mlp(blk.norm2(x))), k_all, v_all
