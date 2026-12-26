"""Base dataset class and shared loading utilities."""

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from operator import index as integer_index

import random

import numpy as np
import torch
from jaxtyping import Int64
from torch import Tensor
from torch.utils.data import Dataset

from ff4dgs.data.types import CameraFrames, FrameData, SceneCameras, SceneFrame, Stage, UnbatchedExample
from ff4dgs.data.view_samplers import ViewSampler, ViewSamplerCfg
from ff4dgs.data.transforms.augmentation import apply_augmentation_shim
from ff4dgs.data.transforms.crop import apply_crop_shim
from ff4dgs.geometry.camera import get_fov


@dataclass
class DatasetCfgCommon:
    name: str                         # dataset name
    input_image_shape: list[int]      # [H, W]
    view_sampler: ViewSamplerCfg      # config for how to sample context/target views from each scene
    max_fov: float | None = None      # reject scenes whose FOV exceeds this (degrees)
    augment: bool = False             # enable image augmentation at train time
    intr_augment: bool = False        # enable random-scale intrinsic augmentation at train time
    aspect_ratio_range: list[float] | None = None  # optional [min_h_over_w, max_h_over_w] train-time shape sampling
    max_retry_per_item: int = 20      # retries with a random scene on failed __getitem__
    skip_initial_frames: int = 0      # train: drop the first N frames; frame N becomes the sequence start
    skip_initial_frames_val: int | None = None  # val (None = skip_initial_frames); test never skips


def _item_rng(dataset) -> np.random.Generator:
    """The current sample's numpy stream (set by __getitem__), or fresh entropy."""
    rng = getattr(dataset, "_rng", None)
    return rng if rng is not None else np.random.default_rng()


class BaseDataset(Dataset, ABC):
    """Abstract base class for all datasets.

    To implement a new dataset, subclass this and:
    1. Implement `load_scene_metadata(scene_path)` — called in parallel for each scene path.
       Return (cam_frames, scene_id, cameras) where cam_frames is CameraFrames.
    2. Implement `load_frames(frames, scene)` — called per batch item to load image data.
    3. In `__init__`, call `super().__init__(...)` then `self._load_scenes(scene_paths)`.
    """

    cfg: DatasetCfgCommon                       # dataset config
    stage: Stage                                # "train" or "val"
    view_sampler: ViewSampler                   # selects which frames to use as context / target
    scene_ids: list[str]                        # ordered scene ids
    scene_to_cameras: dict[str, SceneCameras]   # maps scene_id to cameras used in that scene
    scene_to_frames: dict[str, CameraFrames]    # maps scene_id to {cam_id -> frames} for that scene

    def __init__(self, cfg: DatasetCfgCommon, stage: Stage, view_sampler: ViewSampler) -> None:
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.scene_ids = []
        self.scene_to_cameras = {}
        self.scene_to_frames = {}

    @abstractmethod
    def load_scene_metadata(self, scene_path: str | Path) -> tuple[CameraFrames, str, SceneCameras]:
        """Load all metadata for one scene directory.

        Returns (cam_frames, scene_id, cameras):
          - cam_frames: {cam_id -> [SceneFrame, ...]} for every camera in the scene
          - scene_id:   unique string key used in all lookup dicts
          - cameras:    per-camera intrinsics and extrinsics for every camera in the scene
        """
        ...

    @abstractmethod
    def load_frames(self, frames: list[SceneFrame], scene: str) -> FrameData:
        """Load actual image data for the given frame list.

        Returns FrameData with stacked `images`, `extrinsics`, `intrinsics` in the same order as `frames`.
        """
        ...

    def _load_scenes(self, scene_paths: list[str]) -> None:
        """Parallel metadata loading. Populates scene_to_frames, scene_ids, scene_to_cameras."""
        with ThreadPoolExecutor(max_workers=min(32, len(scene_paths) or 1)) as executor:
            futures = {executor.submit(self.load_scene_metadata, p): p for p in scene_paths}
            for f in as_completed(futures):
                try:
                    frames, s_id, cams = f.result()
                    self.scene_to_frames[s_id]  = frames
                    self.scene_to_cameras[s_id] = cams
                    self.scene_ids.append(s_id)
                except Exception as e:
                    print(f"Warning: failed to load {futures[f]}: {e}")

    def _anchor_sequence_frames(self, scene: str) -> CameraFrames:
        """Common contiguous frame interval of all cameras, minus the skipped leading frames. Its
        first frame is the sequence anchor (temporal_frame 0); loader failures reject the scene
        instead of moving the anchor."""
        if not hasattr(self, "_anchor_frame_lists"):
            self._anchor_frame_lists = {}
        if scene not in self._anchor_frame_lists:
            per_camera = {}
            for camera, frames in self.scene_to_frames[scene].items():
                by_frame = {integer_index(frame["num_frame"]): frame for frame in frames}
                if len(by_frame) != len(frames):
                    raise ValueError(f"Duplicate source frame indices: scene={scene}, camera={camera}")
                per_camera[camera] = by_frame
            common = sorted(set.intersection(*(set(frames) for frames in per_camera.values())))
            if not common or common[-1] - common[0] + 1 != len(common):
                raise ValueError(f"Cameras need one contiguous common frame interval: scene={scene}")
            common = common[self._skip_initial_frames:]
            if not common:
                raise ValueError(f"No frames left after skip_initial_frames: scene={scene}")
            self._anchor_frame_lists[scene] = {
                camera: [frames[t] for t in common] for camera, frames in per_camera.items()
            }
        return self._anchor_frame_lists[scene]

    @property
    def _skip_initial_frames(self) -> int:
        """Leading frames dropped from every train/val sequence (noisy starts); 0 for test."""
        train = int(getattr(self.cfg, "skip_initial_frames", 0) or 0)
        if self.stage == "train":
            return train
        if self.stage == "val":
            val = getattr(self.cfg, "skip_initial_frames_val", None)
            return train if val is None else int(val)
        return 0

    def get_frames_at_timesteps(
        self,
        scene: str,
        time_indices: Int64[Tensor, "num_times"],
        selected_cameras: list[str],
    ) -> list[SceneFrame]:
        """Return frames for the given cameras at the given time indices, in camera-major order."""
        frames = self._anchor_sequence_frames(scene)
        if any(int(t) >= len(frames[cam]) or int(t) < 0 for cam in selected_cameras for t in time_indices):
            raise ValueError(f"Frame index outside common sequence: scene={scene}")
        return [frames[cam][int(t)] for cam in selected_cameras for t in time_indices]

    def get_frames_for_sampler(self, scene: str, num_cameras: int = 1) -> tuple[list[SceneFrame], list[str]]:
        """Randomly select cameras, validate FOV, and return first-camera frames with the selected camera ids."""
        cam_ids = list(self.scene_to_cameras[scene].keys())
        n = min(num_cameras, len(cam_ids))
        selected_cameras = _item_rng(self).choice(cam_ids, size=n, replace=False).tolist()
        first_camera = selected_cameras[0]

        if n != num_cameras:
            raise ValueError(f"Scene {scene} has {n} cameras, requested {num_cameras}")
        frames = self._anchor_sequence_frames(scene)[first_camera]

        if self.cfg.max_fov is not None:
            intr = self.scene_to_cameras[scene][first_camera]["intrinsics"].unsqueeze(0)
            fov  = get_fov(intr).rad2deg()
            if (fov > float(self.cfg.max_fov)).any():
                raise ValueError(f"Field of view too wide: {fov}. Max: {self.cfg.max_fov}")

        return frames, selected_cameras

    def add_timestamps(
        self,
        example: UnbatchedExample,
        frames: list[SceneFrame],
        context_frames: list[SceneFrame],
        target_frames: list[SceneFrame],
    ) -> UnbatchedExample:
        """temporal_frame: source frame offset from the sequence anchor `frames[0]` (frame RoPE);
        timestamp: temporal_frame / timestamp_scale_frames, the global time of rendering. The
        model makes motion time chunk-local itself."""
        # Subtract as integers before converting to FP32, even for large frame indices.
        anchor = integer_index(frames[0]["num_frame"])
        offsets = torch.tensor(
            [integer_index(frame["num_frame"]) - anchor for frame in context_frames + target_frames],
            dtype=torch.float32,
        )
        scale = self.view_sampler.cfg.require_timestamp_scale_frames()
        n = len(context_frames)
        for key, frame in (("context", offsets[:n]), ("target", offsets[n:])):
            example[key]["temporal_frame"] = frame
            example[key]["timestamp"] = frame / scale
        example["timestamp_scale_frames"] = scale
        return example

    def _getitem(
        self,
        index: int,
        num_context: int,
        image_shape: tuple[int, int],
        num_target: int = 0,
        num_cameras: int = 1,
        chunk_sizes: list[int] | None = None,
    ) -> UnbatchedExample:
        """Select cameras, sample frame indices, load images, add times, augment and crop.
        `chunk_sizes`: context frames per camera of A, N, N+1 (None: equal chunks)."""
        scene = self.scene_ids[index]
        frames, selected_cameras = self.get_frames_for_sampler(scene, num_cameras)

        context_indices, target_indices = self.view_sampler.sample(
            scene=scene,
            num_context_views=num_context,
            num_frames=len(frames),
            num_target_views=num_target,
            **({"chunk_sizes": chunk_sizes} if chunk_sizes is not None else {}),
        )

        context_frames = self.get_frames_at_timesteps(scene, context_indices, selected_cameras)
        target_frames  = self.get_frames_at_timesteps(scene, target_indices, selected_cameras)
        n_context      = len(context_frames)

        data = self.load_frames(context_frames + target_frames, scene)

        example: UnbatchedExample = {
            "context":     {"extrinsics": data["extrinsics"][:n_context], "intrinsics": data["intrinsics"][:n_context], "image": data["images"][:n_context]},
            "target":      {"extrinsics": data["extrinsics"][n_context:], "intrinsics": data["intrinsics"][n_context:], "image": data["images"][n_context:]},
            "scene":       f"{self.cfg.name}_{scene}",
            "num_cameras": len(selected_cameras),
        }

        example = self.add_timestamps(example, frames, context_frames, target_frames)
        if chunk_sizes is not None:
            example["chunk_sizes"] = list(chunk_sizes)

        if self.stage == "train" and self.cfg.augment:
            example = apply_augmentation_shim(example, generator=getattr(self, "_torch_gen", None))

        example = apply_crop_shim(
            example=example,
            shape=image_shape,
            intr_aug=(self.stage == "train" and self.cfg.intr_augment),
            rng=getattr(self, "_py_rng", None) or random,
        )
        return example

    def _seed_item(self, seed: int | None) -> None:
        """Per-sample random streams. With a seed (DataSampler: seed, rank and global batch number)
        the sample is a pure function of its tuple, so a resumed run draws the same cameras,
        frames, crops and augmentations; without one, fresh entropy."""
        if seed is None:
            self._rng = self._py_rng = self._torch_gen = None
            return
        self._rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)
        self._torch_gen = torch.Generator().manual_seed(seed)
        self.view_sampler.generator = self._torch_gen

    def __getitem__(self, index_tuple: tuple) -> UnbatchedExample:
        # (idx, num_context, num_target, num_cameras[, height, width[, seed, step]]): DataSampler
        # supplies one shape per batch (collate_fn stacks a local DDP batch), and during training a
        # seed per sample and the batch's global step (warm-up schedules).
        idx, num_context, num_target, num_cameras, *rest = index_tuple
        shape = tuple(rest[:2]) if len(rest) >= 2 else tuple(self.cfg.input_image_shape)
        self._seed_item(rest[2] if len(rest) >= 3 else None)
        self.view_sampler.step_override = rest[3] if len(rest) >= 4 else None
        sizes = list(rest[4]) if len(rest) >= 5 else None  # unequal chunks (A, N, N+1)

        for _ in range(self.cfg.max_retry_per_item):
            try:
                return self._getitem(idx, num_context, shape, num_target, num_cameras, chunk_sizes=sizes)
            except Exception as e:
                last_err = e
                idx = int(_item_rng(self).integers(len(self)))
        raise RuntimeError(f"Failed after {self.cfg.max_retry_per_item} retries. Last error: {last_err}")

    def __len__(self) -> int:
        return len(self.scene_ids)
