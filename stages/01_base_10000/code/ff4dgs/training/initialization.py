"""Explicit weight provenance for weights-only initialization (fresh NoPo4D or a FF4DGS checkpoint;
split or shared motion)."""
from __future__ import annotations

import torch


def split_initialization_state(model, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """NoPo4D geometry (DA3 backbone, depth/camera heads) and motion heads; split motion blocks
    are seeded from NoPo4D blocks motion_split_start-23. The FineSplat tower keeps the weights the
    constructor loaded unless the checkpoint is a FF4DGS checkpoint that holds its own.

    Checkpoints already containing a motion branch are split-model checkpoints:
    their weights are preserved rather than reinitialized; a branch of another
    length (other ``motion_split_start``) is rejected. Shared mode rejects them.
    Without a motion branch, the provenance is read from the appearance tower: a fresh NoPo4D file
    has no `.appearance_tower.` keys; a shared-motion FF4DGS checkpoint has them, and into a split
    model its compatible (name and shape) tower tensors are kept, including the trained colour
    rows, while the split blocks are seeded from its geometry blocks.
    Full Trainer resume never calls this function.
    """
    normalized = {key.removeprefix("model."): value for key, value in state.items()}
    motion_prefix = "encoder.motion_backbone_blocks."
    found = {key[len(motion_prefix):] for key in normalized if key.startswith(motion_prefix)}
    if getattr(model.encoder, "motion_feature_source", "split") in ("shared", "tied"):
        if found:
            raise ValueError("Split-motion checkpoint needs model.encoder.motion_feature_source=split")
        print("Shared initialization: NoPo4D geometry, camera/depth and motion heads; motion reads the "
              "geometry tokens; FineSplat tower from its own weights unless the checkpoint holds one", flush=True)
        return normalized
    expected = model.encoder.motion_backbone_blocks.state_dict()
    start = model.encoder.motion_split_start
    if found:
        if extra := sorted(found - set(expected)):
            raise ValueError(
                f"Split checkpoint motion branch does not match motion_split_start={start}: unexpected {extra[0]}")
        for name, target in expected.items():
            source = normalized.get(motion_prefix + name)
            if source is None or source.shape != target.shape:
                raise ValueError(f"Incomplete split checkpoint motion branch (motion_split_start={start}): {name}")
        return normalized

    # No motion branch: a fresh NoPo4D file (no tower: the constructor's FineSplat weights stay) or
    # a shared FF4DGS checkpoint (its trained tower is kept where compatible with this model).
    tower = {key for key in normalized if ".appearance_tower." in key}
    target_state = model.state_dict() if hasattr(model, "state_dict") else None
    compatible = {key for key in tower if target_state is None or (
        key in target_state and target_state[key].shape == normalized[key].shape)}
    result = {key: value for key, value in normalized.items() if key not in tower or key in compatible}
    for name, target in expected.items():
        block_index, suffix = name.split(".", 1)
        source_key = f"encoder.backbone._aggregator.pretrained.blocks.{int(block_index) + start}.{suffix}"
        source = normalized.get(source_key)
        if source is None or source.shape != target.shape:
            raise ValueError(f"NoPo4D motion initialization missing/mismatched: {source_key}")
        result[motion_prefix + name] = source
    if tower:
        print(f"Split initialization from a shared FF4DGS checkpoint: its geometry and heads; motion blocks "
              f"{start}-23 seeded from its geometry blocks; its FineSplat tower ({len(compatible)} of "
              f"{len(tower)} tensors compatible, the rest from the constructor)", flush=True)
    else:
        print(f"Split initialization: NoPo4D geometry and heads; NoPo4D motion blocks {start}-23; "
              "pretrained FineSplat tower", flush=True)
    return result
