"""Reversible regional DA3 compilation without replacing registered modules.

Attention and mutable KV caches stay eager. Compilation is lazy (first call),
so benchmark forward AND backward warmup separately from steady state.
"""
import torch


def configure_da3_acceleration(vit, *, sync_free=True, compile_rope=False,
                               compile_mlp=False, checkpoint_blocks=False,
                               backend="inductor"):
    """Configure before forward/backward, never between them.

    No parameter/buffer is registered or cast. False restores eager callables.
    fullgraph rejects breaks inside each selected tensor region; it does not
    claim that the entire backbone is one graph. Shape changes may recompile.
    """
    for name, value in (("sync_free", sync_free), ("compile_rope", compile_rope),
                        ("compile_mlp", compile_mlp), ("checkpoint_blocks", checkpoint_blocks)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be bool")
    vit._ff4dgs_rope_sync_free = sync_free
    vit._ff4dgs_compile_rope = compile_rope
    vit._ff4dgs_checkpoint_blocks = checkpoint_blocks
    options = dict(backend=backend, dynamic=True, fullgraph=True)
    if backend == "inductor":
        options["options"] = {"compile_threads": 1}
    ropes = {b.attn.rope for b in vit.blocks if b.attn.rope is not None}
    for rope in ropes:
        original = getattr(rope, "_ff4dgs_eager_components", None)
        if compile_rope and original is None:
            rope._ff4dgs_eager_components = rope._apply_components
            rope._apply_components = torch.compile(rope._apply_components, **options)
        elif not compile_rope and original is not None:
            rope._apply_components = original
            del rope._ff4dgs_eager_components
    for block in vit.blocks:
        if compile_mlp:
            block.mlp.compile(**options)
        else:
            block.mlp._compiled_call_impl = None
