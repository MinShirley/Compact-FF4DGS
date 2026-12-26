"""Shared by inference and evaluation: arguments, configuration, strict checkpoint loading, data helpers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path,
                        help="Training directory containing .hydra/config.yaml (default: config/main.yaml)")
    parser.add_argument("--checkpoint", type=Path, help="Lightning .ckpt, .safetensors, or HF model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--scene", action="append", help="Exact EXO4D scene id; repeat for evaluation")
    parser.add_argument("--list-scenes", action="store_true", help="List eligible scene ids without loading a model")
    parser.add_argument("--seed", type=int, default=111123)
    parser.add_argument("--num-cameras", type=positive, default=4)
    parser.add_argument("--height", type=positive, default=448)
    parser.add_argument("--width", type=positive, default=336)
    parser.add_argument("--eager", action="store_true", help="Disable regional compilation for this process")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="Hydra/config override")


def parse_arguments(parser, argv):
    args = parser.parse_args(argv)
    if not args.list_scenes and args.checkpoint is None:
        parser.error("--checkpoint is required unless --list-scenes is used")
    return args


def config_source(args) -> str:
    return str(args.run_dir) if args.run_dir else "config/main.yaml"


def _plain(value):
    """A code default as an OmegaConf-storable value."""
    import dataclasses
    if dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def fill_code_defaults(node, cls) -> list[str]:
    """Add the fields a saved config node lacks, with their backward-compatible dataclass code
    defaults (recursively), so `--override` can set keys introduced after the run was saved.
    Present keys are untouched; preset (config/*.yaml) values are never copied. Returns the
    added dotted keys."""
    import dataclasses
    from omegaconf import DictConfig, OmegaConf
    from ff4dgs.model.backbone import BACKBONE_CFGS

    added = []
    for field in dataclasses.fields(cls):
        if field.default is not dataclasses.MISSING:
            default = field.default
        elif field.default_factory is not dataclasses.MISSING:
            default = field.default_factory()
        else:
            default = dataclasses.MISSING
        if field.name not in node:
            # Tuples would come back as lists (dacite rejects them); those keep the dataclass default.
            if default is not dataclasses.MISSING and not isinstance(default, tuple):
                node[field.name] = _plain(default)
                added.append(field.name)
            continue
        # Never resolve here: saved run configs hold Hydra-only interpolations such as
        # train.output_path = ...${now:...}, whose resolver does not exist outside Hydra.
        if OmegaConf.is_interpolation(node, field.name):
            continue
        sub = node._get_node(field.name)
        if not isinstance(sub, DictConfig):
            continue
        if field.name == "backbone" and "name" in sub and sub.name in BACKBONE_CFGS:
            nested = BACKBONE_CFGS[sub.name]
        elif dataclasses.is_dataclass(default):
            nested = type(default)
        elif isinstance(field.type, type) and dataclasses.is_dataclass(field.type):
            nested = field.type
        else:
            continue
        added += [f"{field.name}.{key}" for key in fill_code_defaults(sub, nested)]
    return added


# Keys of saved run configs that no longer exist in code (dropped on load). Feature flags among
# them must be off: a run that used a removed feature cannot be reproduced and is rejected.
RETIRED_CONFIG_KEYS = (
    ("model.encoder.motion_encoder", "lifespan_aux_head", "lifespan now uses velocity-head channel 8 directly"),
    ("train", "inter_chunk_gs_select", "static inter-chunk bank removed (use train.temporal_bank_gs_select)"),
    ("train", "inter_chunk_static_flow_threshold", "static inter-chunk bank removed"),
    ("train", "intra_gs_select", "intra-only selection removed (train.temporal_bank_gs_select includes the intra stage)"),
    ("loss.optical_flow", "weight_sparse_velocities", "moved to loss.sparse_velocity.weight"),
    ("train", "temporal_bank_skip_vanishing", "always on since 2026-11-16 (shared-boundary coverage bug fix)"),
    ("loss.lifespan_prior", "center", "log-normal lifespan prior removed (barrier only)"),
    ("loss.lifespan_prior", "width", "log-normal lifespan prior removed (barrier only)"),
)
RETIRED_FEATURE_FLAGS = {"inter_chunk_gs_select", "intra_gs_select"}


def fill_saved_config_defaults(raw) -> list[str]:
    """Drop removed aux configuration, then fill code defaults for saved model/train sections."""
    import warnings
    from omegaconf import DictConfig, OmegaConf, open_dict
    from ff4dgs.model.decoder.config import Decoder4DGSCfg
    from ff4dgs.model.encoder.config import EncoderNoPo4DCfg
    from ff4dgs.training.config import TrainCfg

    for section, key, note in RETIRED_CONFIG_KEYS:
        node = OmegaConf.select(raw, section)
        if not isinstance(node, DictConfig) or key not in node:
            continue
        if key in RETIRED_FEATURE_FLAGS and bool(node[key]):
            raise ValueError(f"Saved config enables the removed feature {section}.{key}: {note}")
        with open_dict(node):
            del node[key]
        warnings.warn(f"Ignoring removed config key {section}.{key}: {note}", UserWarning, stacklevel=2)
    added = []
    for path, cls in (("model.encoder", EncoderNoPo4DCfg), ("model.decoder", Decoder4DGSCfg), ("train", TrainCfg)):
        section, node = path.split("."), raw
        for key in section:
            node = node.get(key) if node is not None else None
        if node is not None:
            added += [f"{path}.{key}" for key in fill_code_defaults(node, cls)]
    return added


def load_configuration(args, *, test_stage=False):
    """Run config (or config/main.yaml) with a fixed input shape, no augmentation and no sampler warm-up.

    test_stage: keep the leading source frames that train/val sampling skips (inference)."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from ff4dgs.config.root import load_typed_root_config
    from ff4dgs.config.runtime import set_cfg

    config_file = getattr(args, "config_file", None)  # an effective config saved by an inference run
    if config_file is not None or args.run_dir is not None:
        raw = OmegaConf.load(config_file if config_file is not None else args.run_dir / ".hydra/config.yaml")
        fill_saved_config_defaults(raw)  # old runs: new keys get their code defaults, so they can be overridden
        OmegaConf.set_struct(raw, True)
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(args.override))
    else:
        with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
            raw = compose(config_name="main", overrides=list(args.override))
    if args.eager:
        raw.model.encoder.backbone.compile_rope = False
        raw.model.encoder.backbone.compile_mlp = False
        raw.model.encoder.gaussian_head.appearance_tower.compile_temporal_rope = False
    # Saved Hydra configs may contain ${now:...}; this standalone process has no Hydra job.
    raw.train.output_path = str(args.output.resolve())
    data = raw.dataset.exo4d_otf
    data.view_sampler.warm_up_steps = 0
    if args.input_stride is not None:
        data.view_sampler.min_gap = args.input_stride
        data.view_sampler.gap = args.input_stride
    data.aspect_ratio_range = None
    data.augment = False
    data.intr_augment = False
    data.input_image_shape = [args.height, args.width]
    for key in ("skip_initial_frames", "skip_initial_frames_val"):
        if test_stage and key in data:  # absent keys default to no skip
            data[key] = 0
    if data.sequence_list_root is not None:
        path = Path(data.sequence_list_root)
        data.sequence_list_root = str(path if path.is_absolute() else ROOT / path)
    set_cfg(raw)
    return raw, load_typed_root_config(raw)


def seed_all(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def scene_seed(seed: int, scene: str) -> int:
    """Scene identity determines the seed, so --scene and a full-split run sample the same way."""
    return (seed + int(hashlib.sha256(scene.encode()).hexdigest()[:8], 16)) % (2**31)


def load_checkpoint(model, path: Path) -> dict:
    import torch
    import warnings

    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        raw, step = load_file(str(path), device="cpu"), None
    else:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        raw, step = payload.get("state_dict", payload), payload.get("global_step")
    # Lightning checkpoints also hold losses/metrics; keep only the reconstruction model.
    wrapped = any(k.startswith("model.") for k in raw)
    state = {k[6:]: v for k, v in raw.items() if k.startswith("model.")} if wrapped else raw
    ignored_non_model = len(raw) - len(state)
    deprecated = [k for k in state if k.startswith("encoder.motion_encoder.velocity_head.lifespan_head.")]
    if deprecated:
        state = {k: v for k, v in state.items() if k not in deprecated}
        warnings.warn(f"Ignoring {len(deprecated)} removed lifespan-head checkpoint tensors", UserWarning, stacklevel=2)
    expected = model.state_dict()
    missing, unexpected = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    mismatched = [k for k in expected.keys() & state.keys() if expected[k].shape != state[k].shape]
    if missing or unexpected or mismatched:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}, shape={mismatched}")
    model.load_state_dict(state, strict=True)
    return {"path": str(path.resolve()), "global_step": step, "model_keys": len(state),
            "ignored_non_model_keys": ignored_non_model,
            "ignored_deprecated_model_keys": len(deprecated)}


def build_model(cfg, checkpoint):
    import torch
    from ff4dgs.model import get_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Gaussian rendering; select a GPU with CUDA_VISIBLE_DEVICES")
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.train.allow_tf32)
    model = get_model(cfg.model.encoder, cfg.model.decoder)
    info = load_checkpoint(model, checkpoint)
    model.configure_intra_gs_selection(cfg.train, info["global_step"])
    return model.eval().requires_grad_(False).to("cuda:0"), info


def create_dataset(cfg, split, seed):
    import torch
    from ff4dgs.data import get_dataset
    from ff4dgs.utils.step_tracker import StepTracker

    generator = torch.Generator().manual_seed(seed)
    return get_dataset(cfg.dataset, split, StepTracker(), generator=generator), generator


def select_scenes(dataset, names, num_cameras):
    eligible = {s: i for i, s in enumerate(dataset.scene_ids)
                if len(dataset.scene_to_cameras[s]) >= num_cameras}
    if names:
        requested = list(dict.fromkeys(names))
        invalid = [s for s in requested if s not in eligible]
        if invalid:
            raise ValueError(f"Unknown scene or fewer than {num_cameras} cameras: {invalid}; use --list-scenes")
        return [(s, eligible[s]) for s in requested]
    return sorted(eligible.items())


def to_device(value, device="cuda:0"):
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(v, device) for v in value)
    return value


def close_dataset(dataset):
    captures = getattr(dataset, "_captures", None)
    if captures is not None:
        captures.close_all()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
