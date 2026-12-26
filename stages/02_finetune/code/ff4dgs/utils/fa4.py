"""Load the actual FA4 CuTe API lazily (FF4DGS environment: 4.0.0b38)."""

from functools import lru_cache


def flash_attn_func():
    from flash_attn.cute.interface import flash_attn_func as implementation

    return implementation


@lru_cache(maxsize=1)
def optional_flash_attn_func():
    """Return FA4 when importable; missing dependencies use SDPA instead.

    Cache dependency discovery, not kernel execution. Kernel/runtime failures
    still propagate rather than silently changing a running training job.
    """
    try:
        return flash_attn_func()
    except (ImportError, OSError):
        return None
