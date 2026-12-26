"""Read the preprocessed evaluation images from lossless RGB camera videos."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch


class VideoFrames:
    def __init__(self, folder, record):
        self.path = folder / record["file"]
        self.source_indices = record["source_indices"]
        self.offsets = {source: index for index, source in enumerate(self.source_indices)}
        if len(self.offsets) != len(self.source_indices):
            raise ValueError(f"Duplicate source frame indices in {self.path}")
        self.capture = None
        self.position = -1
        self.last = None

    def read(self, source_frame):
        index = self.offsets[source_frame]
        if index == self.position:
            return self.last
        if self.capture is None:
            self.capture = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            if not self.capture.isOpened():
                raise RuntimeError(f"Cannot open {self.path}")
            if int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(self.offsets):
                raise RuntimeError(f"Unexpected frame count in {self.path}")
        capture = self.capture
        gap = index - self.position
        if 1 <= gap <= 8:
            for _ in range(gap - 1):
                if not capture.grab():
                    raise RuntimeError(f"Cannot skip to frame {source_frame} in {self.path}")
        elif not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise RuntimeError(f"Cannot seek to frame {source_frame} in {self.path}")
        success, image = capture.read()
        if not success or image.shape != (448, 448, 3):
            raise RuntimeError(f"Cannot decode a 448×448 RGB frame at {source_frame} in {self.path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.last = torch.from_numpy(rgb).permute(2, 0, 1)
        self.position = index
        return self.last

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.last = None
        self.position = -1


def load_cameras(folder):
    manifest = json.loads((folder / "video_manifest.json").read_text())
    return {camera: VideoFrames(folder, record) for camera, record in manifest["cameras"].items()}


class N3DVScene:
    def __init__(self, folder: Path):
        self.videos = load_cameras(folder)
        with np.load(folder / "cameras.npz", allow_pickle=False) as parameters:
            self.c2w = torch.from_numpy(parameters["c2w"])
            self.intrinsics = torch.from_numpy(parameters["intrinsics"])
            self.camera_ids = parameters["camera_ids"].tolist()
            self.input_cameras = parameters["input_cameras"].tolist()
            self.target_camera = int(parameters["target_camera"])
            self.last_input_frame = int(parameters["last_input_frame"])
            self.frames = self.last_input_frame + 1
            self.fps = float(parameters["fps"])

    def open(self, args):
        if (args.height, args.width) != (448, 448):
            raise ValueError("The bundled N3DV images are 448×448.")
        return self.c2w, self.intrinsics, self, self.camera_ids

    def read(self, camera, frame):
        return self.videos[f"cam{camera:02d}"].read(frame).float() / 255

    def close(self):
        for video in self.videos.values():
            video.close()


class ExoReconScene:
    def __init__(self, folder: Path):
        self.folder = folder
        self.videos = load_cameras(folder)
        with np.load(folder / "cameras.npz", allow_pickle=False) as parameters:
            self.cameras = parameters["camera_ids"].tolist()
            self.source_times = parameters["source_frame_numbers"]
            self.frame_count = self.source_times.shape[1]
            self.extrinsics = torch.from_numpy(parameters["extrinsics"])
            self.intrinsics = torch.from_numpy(parameters["intrinsics"])
        # The original EgoExo loader normalizes via float16 before converting to float32.
        self.normalization = torch.from_numpy((np.arange(256, dtype=np.float16) / 255).astype(np.float32))
        self.camera_indices = {camera: index for index, camera in enumerate(self.cameras)}
        self.frames = {
            camera: [
                {"camera_id": camera, "num_frame": int(source), "index": index}
                for index, source in enumerate(self.source_times[self.camera_indices[camera]])
            ]
            for camera in self.cameras
        }

    def open(self, cfg, split, seed):
        return self, None

    def _anchor_sequence_frames(self, scene):
        if scene != self.folder.name:
            raise ValueError(f"Scene {scene!r} is outside this example.")
        return self.frames

    def get_frames_at_timesteps(self, scene, time_indices, selected_cameras):
        frames = self._anchor_sequence_frames(scene)
        return [frames[camera][int(index)] for camera in selected_cameras for index in time_indices]

    def load_frames(self, frames, scene):
        images, indices = [], []
        for frame in frames:
            camera = frame["camera_id"]
            image = self.videos[camera].read(frame["index"])
            images.append(self.normalization[image.long()])
            indices.append(self.camera_indices[camera])
        # Preserve the CUDA layout of the original cropped batch.
        return {
            "images": torch.stack(images).contiguous(memory_format=torch.channels_last),
            "extrinsics": self.extrinsics[indices],
            "intrinsics": self.intrinsics[indices],
        }

    def close(self):
        for video in self.videos.values():
            video.close()


def already_preprocessed(views, shape):
    if views["image"].shape[-2:] != tuple(shape):
        raise ValueError(f"Image size does not match the saved crop {shape}.")
    return views
