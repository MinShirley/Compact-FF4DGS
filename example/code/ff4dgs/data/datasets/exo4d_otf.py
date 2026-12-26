"""Ego-Exo4D dataset decoded on the fly from the raw per-camera MP4s.

Calibration comes from exo4d_calib (load_calibration, scale_intrinsics); frames are undistorted,
converted BGR -> RGB and scaled to float16 / 255 per request. Captures stay open in a small LRU
pool per worker; consecutive requests on one camera use sequential reads instead of seeks.
"""

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from omegaconf import MISSING

import cv2
import numpy as np
import torch

from ff4dgs.data.datasets.base import BaseDataset, DatasetCfgCommon
from ff4dgs.data.types import CameraFrames, FrameData, SceneCameras, SceneFrame, Stage
from ff4dgs.data.view_samplers import ViewSampler
from ff4dgs.geometry.camera import convert_intrinsics

# Same calibration helpers as the HDF5 preprocessing.
from ff4dgs.data.datasets.exo4d_calib import load_calibration, scale_intrinsics

from ff4dgs.paths import ROOT

CACHE_VERSION = 1  # independent cache namespace from dataset_exo4d.py's CACHE_VERSION
CACHE_KEYS = ["scene_to_frames", "scene_ids", "camera_ids", "scene_to_cameras", "_video_paths", "_undist_maps"]


@dataclass
class DatasetExo4DOTFCfg(DatasetCfgCommon):
    root: Path = MISSING                    # raw EgoExo4D root (contains takes/, takes.json)
    sequence_list_root: Path | None = None   # where sequences_{stage}.txt lives; defaults to `root`
    max_open_captures: int = 16              # bounded LRU pool of open cv2.VideoCapture handles per worker
    max_sequential_gap: int = 8              # decode small forward gaps with grab(); 0 keeps seek-per-gap
    ffmpeg_threads: int = 2                  # FFmpeg decoder threads per open capture (0 = FFmpeg default,
                                             # ~87 threads each: 16 captures x 16 workers x 4 ranks hit EAGAIN)
    decode_threads: int = 4                  # cameras of one sample decoded concurrently (one video file each);
                                             # OpenCV releases the GIL. 1 = one camera after the other.
    cache_dir: Path | None = None            # where metadata caches are written; null = FF4DGS outputs/cache_otf.
                                             # `root`/.cache_otf is only read, never written (shared dataset).


@dataclass
class DatasetExo4DOTFCfgWrapper:
    exo4d_otf: DatasetExo4DOTFCfg


_UINT8_TO_FLOAT16 = np.arange(256, dtype=np.float16) / 255.0
_UINT8_TO_FLOAT16.setflags(write=False)


def _undistort_bgr_frame(frame_bgr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Preserve the original float16 cast/divide rounding for every uint8 value."""
    undistorted = cv2.remap(frame_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    frame_rgb   = cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB)
    if frame_rgb.dtype == np.uint8:
        return _UINT8_TO_FLOAT16[frame_rgb]
    return frame_rgb.astype(np.float16) / 255.0


def compute_undistortion_maps(video_paths: dict[str, Path], calib: dict) -> dict[str, tuple]:
    """Same helper as the HDF5 preprocessing."""
    undistortion_maps = {}
    for cam_id, video_path in video_paths.items():
        cap = cv2.VideoCapture(str(video_path))
        ok, first_frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Cannot read first frame for camera '{cam_id}'")

        frame_height, frame_width = first_frame.shape[:2]
        K    = calib[cam_id]["K"]
        dist = calib[cam_id]["dist"]
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            K, dist, np.eye(3), K,
            (frame_width, frame_height),
            cv2.CV_16SC2,
        )
        undistortion_maps[cam_id] = (map_x, map_y)

    return undistortion_maps


# The crop/resize shim below is copied verbatim from
# src/dataset/shims/crop_shim.py so OTF uses the same preprocessing locally.
class _CaptureCache:
    """Bounded LRU pool of open cv2.VideoCapture handles, one per video path.

    Small forward gaps use grab()/read() up to max_sequential_gap. Large gaps,
    duplicates and backward requests seek absolutely. Failed sequential reads
    retry by absolute seek; a failed retry clears the tracked position.
    """

    def __init__(self, max_open: int, max_sequential_gap: int = 8, ffmpeg_threads: int = 2) -> None:
        if max_open < 1 or max_sequential_gap < 0:
            raise ValueError("max_open must be positive and max_sequential_gap nonnegative")
        self.max_open = max_open
        self.max_sequential_gap = max_sequential_gap
        self.ffmpeg_threads = ffmpeg_threads
        self._caps: OrderedDict[str, cv2.VideoCapture] = OrderedDict()
        self._last_pos: dict[str, int] = {}
        # Guards the pool bookkeeping. One path is read by one thread at a time (a sample decodes
        # each camera in its own task), and at most max_open paths are in use together, so the
        # least recently used handle that gets evicted is never one being read.
        self._lock = threading.Lock()

    def __getstate__(self):  # spawned workers pickle the dataset before any capture is open
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def _get(self, path: str) -> cv2.VideoCapture:
        with self._lock:
            cap = self._caps.get(path)
            if cap is not None:
                self._caps.move_to_end(path)
                return cap
            evicted = None
            if len(self._caps) >= self.max_open:
                old_path, evicted = self._caps.popitem(last=False)
                self._last_pos.pop(old_path, None)
            self._caps[path] = None  # reserve the slot; the slow open runs outside the lock
        if evicted is not None:
            evicted.release()
        params = [cv2.CAP_PROP_N_THREADS, self.ffmpeg_threads] if self.ffmpeg_threads > 0 else []
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, params)
        if not cap.isOpened():
            with self._lock:
                self._caps.pop(path, None)
            raise RuntimeError(f"Failed to open video: {path}")
        with self._lock:
            self._caps[path] = cap
        return cap

    def read(self, path: str, frame_idx: int) -> np.ndarray:
        cap = self._get(path)
        last = self._last_pos.get(path)
        gap = frame_idx - last if last is not None else None
        sequential = gap is not None and 1 <= gap <= max(1, self.max_sequential_gap)
        ok, frame_bgr = False, None
        if sequential:
            # Decode intervening frames without materializing BGR arrays. A failed
            # grab/read invalidates our position and retries the exact requested frame.
            try:
                for _ in range(gap - 1):
                    if not cap.grab():
                        break
                else:
                    ok, frame_bgr = cap.read()
            except cv2.error:
                pass  # Retry via an absolute seek after a backend decode error.
        if not ok:
            self._last_pos.pop(path, None)
            try:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
                    ok, frame_bgr = cap.read()
            except cv2.error as exc:
                raise RuntimeError(f"Failed to read frame {frame_idx} from {path}") from exc
        if not ok:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {path}")
        self._last_pos[path] = frame_idx
        return frame_bgr

    def close_all(self) -> None:
        for cap in self._caps.values():
            if cap is not None:
                cap.release()
        self._caps.clear()
        self._last_pos.clear()


class DatasetExo4DOTF(BaseDataset):
    """Exo4D dataset: same semantics as DatasetExo4D, but sources frames by
    decoding the raw MP4s on demand instead of reading a pre-built HDF5."""

    cfg: DatasetExo4DOTFCfg
    camera_ids: dict[str, list[str]]        # scene_id -> sorted cam ids
    _video_paths: dict[str, dict]           # scene_id -> {cam_id -> Path}
    _undist_maps: dict[str, dict]           # scene_id -> {cam_id -> (map_x, map_y)}

    def __init__(self, cfg: DatasetExo4DOTFCfg, stage: Stage, view_sampler: ViewSampler) -> None:
        super().__init__(cfg, stage, view_sampler)
        self.camera_ids   = {}
        self._video_paths = {}
        self._undist_maps = {}
        self.data_root    = Path(cfg.root)
        self._captures    = _CaptureCache(cfg.max_open_captures, cfg.max_sequential_gap, cfg.ffmpeg_threads)
        self._decode_threads = max(1, min(int(cfg.decode_threads), cfg.max_open_captures))
        self._decode_pool: ThreadPoolExecutor | None = None  # created lazily, i.e. after any worker fork

        list_root  = Path(cfg.sequence_list_root) if cfg.sequence_list_root else self.data_root
        data_index = [l.strip() for l in (list_root / f"sequences_{stage}.txt").read_text().splitlines() if l.strip()]
        self._load_index(data_index, stage)

    def _load_index(self, data_index: list[str], stage: Stage) -> None:
        import hashlib
        import pickle

        content_hash = hashlib.md5("\n".join(data_index).encode()).hexdigest()[:12]
        cache_name   = f"metadata_{stage}_v{CACHE_VERSION}_{content_hash}.pkl"
        cache_dir    = Path(self.cfg.cache_dir) if self.cfg.cache_dir else ROOT / "outputs" / "cache_otf"
        cache_path   = cache_dir / cache_name
        shared_cache = self.data_root / ".cache_otf" / cache_name
        if not cache_path.exists() and shared_cache.exists():
            cache_path = shared_cache

        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    self.__dict__.update(pickle.load(f))
                print(f"Exo4D-OTF {stage}: loaded {len(self.scene_ids)} scenes from cache")
                return
            except Exception as e:
                print(f"Cache load failed: {e}. Rebuilding.")

        self._load_scenes([str(self.data_root / "takes" / item) for item in data_index])

        cache_path = cache_dir / cache_name
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_path, "wb") as f:
                pickle.dump({k: getattr(self, k) for k in CACHE_KEYS}, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            print(f"Warning: failed to save cache: {e}")
        print(f"Exo4D-OTF {stage}: loaded {len(self.scene_ids)} scenes")

    def load_scene_metadata(self, scene_path: str | Path) -> tuple[CameraFrames, str, SceneCameras]:
        """Locate raw MP4s + calibration for one take and precompute undistortion
        maps, mirroring preprocess_exo.py's process_sequence exactly (same steps
        and order), but without ever calling write_hdf5."""
        take_dir  = Path(scene_path)
        take_name = take_dir.name
        video_dir = take_dir / "frame_aligned_videos" / "downscaled" / "448"
        video_files = sorted(video_dir.glob("cam*.mp4"))
        if not video_files:
            raise FileNotFoundError(f"no cam*.mp4 files found in {video_dir}")

        calib = load_calibration(take_dir / "trajectory")
        if calib is None:
            raise FileNotFoundError(f"gopro_calibs.csv not found for {take_name}")

        video_paths: dict[str, Path] = {}
        frame_counts: dict[str, int] = {}
        for vf in video_files:
            cam_id = vf.stem
            if cam_id not in calib:
                raise KeyError(f"no calibration entry for camera '{cam_id}'")
            cap = cv2.VideoCapture(str(vf))
            width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_counts[cam_id] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            calib[cam_id]["K"] = scale_intrinsics(calib[cam_id]["K"], width, height)  # same as prepare_cameras
            video_paths[cam_id] = vf

        undist_maps = compute_undistortion_maps(video_paths, calib)  # copied preprocess_exo.py implementation
        frame_height, frame_width = next(iter(undist_maps.values()))[0].shape[:2]
        num_frames = min(frame_counts.values())  # same cross-camera sync rule as write_hdf5

        sorted_cam_ids = sorted(video_paths.keys())
        scene_cameras: SceneCameras = {
            cam_id: {
                "intrinsics": convert_intrinsics(
                    calib[cam_id]["K"][0, 0], calib[cam_id]["K"][1, 1],
                    calib[cam_id]["K"][0, 2], calib[cam_id]["K"][1, 2],
                    frame_width, frame_height,
                ),
                "extrinsics": torch.tensor(calib[cam_id]["ext"], dtype=torch.float32),
            }
            for cam_id in sorted_cam_ids
        }

        cam_frames: CameraFrames = {
            cam_id: [{"scene_path": str(take_dir), "num_frame": t, "camera_id": cam_id, "extrinsics": None} for t in range(num_frames)]
            for cam_id in sorted_cam_ids
        }

        self.camera_ids[take_name]   = sorted_cam_ids
        self._video_paths[take_name] = video_paths
        self._undist_maps[take_name] = undist_maps
        return cam_frames, take_name, scene_cameras

    def load_frames(self, frames: list[SceneFrame], scene: str) -> FrameData:
        """Decode the requested (camera, timestep) pairs on demand and undistort
        them with the exact recipe write_hdf5 would have used, instead of
        reading pre-undistorted pixels back out of an HDF5 file."""
        if not frames:
            raise ValueError("No frames provided")

        video_paths = self._video_paths[scene]
        undist_maps = self._undist_maps[scene]
        cameras     = self.scene_to_cameras[scene]

        by_cam: dict[str, set[int]] = {}
        for f in frames:
            by_cam.setdefault(f["camera_id"], set()).add(f["num_frame"])

        def decode_camera(cam_id: str) -> list[tuple[tuple[str, int], np.ndarray]]:
            path = str(video_paths[cam_id])
            map_x, map_y = undist_maps[cam_id]
            # ascending order keeps the sequential-read fast path hot
            return [((cam_id, t), _undistort_bgr_frame(self._captures.read(path, t), map_x, map_y))
                    for t in sorted(by_cam[cam_id])]

        # Cameras are separate video files: decode them concurrently. Pixels do not depend on the
        # thread count; no random number is drawn here.
        if self._decode_threads > 1 and len(by_cam) > 1:
            if self._decode_pool is None:
                self._decode_pool = ThreadPoolExecutor(self._decode_threads, thread_name_prefix="ff4dgs-decode")
            per_camera = list(self._decode_pool.map(decode_camera, by_cam))
        else:
            per_camera = [decode_camera(cam_id) for cam_id in by_cam]
        decoded: dict[tuple[str, int], np.ndarray] = {key: image for items in per_camera for key, image in items}

        raw = np.stack([decoded[(f["camera_id"], f["num_frame"])] for f in frames])
        return {
            "images":     torch.from_numpy(raw).permute(0, 3, 1, 2).float(),
            "extrinsics": torch.stack([cameras[f["camera_id"]]["extrinsics"] for f in frames]),
            "intrinsics": torch.stack([cameras[f["camera_id"]]["intrinsics"] for f in frames]),
        }
