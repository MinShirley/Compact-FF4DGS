"""Repo root and local pretrained weights.

DA3 and SEA-RAFT are vendored under ff4dgs/vendor/, so nothing is read from third_party/ at runtime.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = Path(os.environ.get("FF4DGS_CKPT_DIR", ROOT / "checkpoints"))


def resolve_pretrained(hf_id: str) -> str:
    """Map a HF model id to its local copy under CKPT_DIR, or return the id unchanged."""
    name = hf_id.split("/")[-1]
    for local in (CKPT_DIR / name, CKPT_DIR / f"SEA-RAFT-{name}"):
        if (local / "model.safetensors").exists():
            return str(local)
    return hf_id
