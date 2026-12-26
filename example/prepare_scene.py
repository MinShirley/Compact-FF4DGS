"""Convert raw N3DV scenes or EgoExo4D takes into the scene format read by run.py.

python example/prepare_scene.py n3dv /path/to/N3DV/cut_roasted_beef
python example/prepare_scene.py exorecon /path/to/EgoExo4D/takes/iiith_cooking_123_2

Images and calibration go through the same steps as the loaders in example/code/ff4dgs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

EXAMPLE = Path(__file__).resolve().parent
os.environ.setdefault("FF4DGS_ROOT", str(EXAMPLE / "code"))
sys.path.insert(0, str(EXAMPLE / "code"))

SIZE = 448
LAST_FRAME = 294  # 49 chunks of 4 inputs at stride 2, sharing one boundary frame


def write_video(path, frames, fps):
    """Encode RGB uint8 frames losslessly, then decode them again to check every pixel."""
    command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE}x{SIZE}", "-r", str(fps), "-i", "pipe:0",
               "-c:v", "libx264rgb", "-crf", "0", str(path)]
    written, decoded = hashlib.sha256(), hashlib.sha256()
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            if frame.shape != (SIZE, SIZE, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Expected a {SIZE}x{SIZE} RGB uint8 frame, got {frame.shape} {frame.dtype}")
            data = np.ascontiguousarray(frame).tobytes()
            written.update(data)
            encoder.stdin.write(data)
    finally:
        encoder.stdin.close()
        status = encoder.wait()
    if status:
        raise RuntimeError(f"FFmpeg failed for {path}")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    while True:
        success, image = capture.read()
        if not success:
            break
        decoded.update(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes())
    capture.release()
    if decoded.hexdigest() != written.hexdigest():
        raise RuntimeError(f"{path} is not lossless")
    return written.hexdigest()


def save_scene(folder, videos, video_fps, **calibration):
    """`videos`: camera name -> (source frame indices, iterator of RGB uint8 frames)."""
    (folder / "videos").mkdir(parents=True)
    cameras = {}
    for name, (indices, frames) in videos.items():
        digest = write_video(folder / "videos" / f"{name}.mp4", frames, video_fps)
        cameras[name] = {"file": f"videos/{name}.mp4", "source_indices": indices, "decoded_rgb_sha256": digest}
        print(f"{folder.name} {name}: {len(indices)} frames", flush=True)
    np.savez(folder / "cameras.npz", **calibration)
    # Written last: run.py only lists folders that contain the manifest.
    (folder / "video_manifest.json").write_text(json.dumps({
        "encoding": "H.264 lossless RGB (libx264rgb, CRF 0)", "image_shape": [SIZE, SIZE], "cameras": cameras,
    }, indent=2) + "\n")


def prepare_n3dv(source, folder, input_cameras, target_camera):
    from ff4dgs.inference.n3dv import open_n3dv_scene

    available = {int(path.stem[3:]) for path in source.glob("cam*.mp4")}
    if input_cameras is None:
        # coffee_martini has no cam15; the evaluation uses cam16 instead.
        input_cameras = [5, 10, 15 if 15 in available else 16, 20]
    c2w, intrinsics, reader, camera_ids = open_n3dv_scene(argparse.Namespace(
        scene_root=source, height=SIZE, width=SIZE, preprocess="center-crop", camera_id_mapping="filename",
        input_cameras=input_cameras, target_camera=target_camera,
    ))
    try:
        if reader.frames <= LAST_FRAME:
            raise ValueError(f"{source} has {reader.frames} frames, {LAST_FRAME + 1} are needed")

        def frames(camera, indices):
            for index in indices:
                yield reader.read(camera, index).mul(255).round().byte().permute(1, 2, 0).numpy()

        videos = {}
        for camera in [target_camera, *input_cameras]:
            indices = list(range(0, LAST_FRAME + 1, 1 if camera == target_camera else 2))
            videos[f"cam{camera:02d}"] = (indices, frames(camera, indices))
        save_scene(folder, videos, reader.fps, c2w=c2w.numpy(), intrinsics=intrinsics.numpy(),
                   camera_ids=np.array(camera_ids), fps=reader.fps, input_cameras=np.array(input_cameras),
                   target_camera=target_camera, source_frames=reader.frames, last_input_frame=LAST_FRAME)
    finally:
        reader.close()


def prepare_exorecon(source, folder):
    from ff4dgs.data.datasets.exo4d_calib import load_calibration, scale_intrinsics
    from ff4dgs.data.datasets.exo4d_otf import compute_undistortion_maps
    from ff4dgs.data.transforms.crop import center_crop
    from ff4dgs.geometry.camera import convert_intrinsics

    paths = {path.stem: path for path in sorted(
        (source / "frame_aligned_videos" / "downscaled" / "448").glob("cam*.mp4"))}
    if len(paths) != 4:
        raise ValueError(f"{source}: expected four exocentric videos, found {sorted(paths)}")
    calibration = load_calibration(source / "trajectory")
    if calibration is None:
        raise FileNotFoundError(f"{source / 'trajectory' / 'gopro_calibs.csv'} not found")

    counts, intrinsics, shapes = [], [], set()
    for name, path in paths.items():
        capture = cv2.VideoCapture(str(path))
        width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        counts.append(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        capture.release()
        if min(width, height) != SIZE:
            raise ValueError(f"{path} is {width}x{height}; use the EgoExo4D part downscaled_takes/448")
        shapes.add((height, width))
        k = scale_intrinsics(calibration[name]["K"], width, height)
        calibration[name]["K"] = k
        intrinsics.append(convert_intrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], width, height))
    if len(shapes) != 1:
        raise ValueError(f"{source}: cameras have different image sizes {shapes}")
    if min(counts) <= LAST_FRAME:
        raise ValueError(f"{source} has {min(counts)} frames, {LAST_FRAME + 1} are needed")
    height, width = shapes.pop()
    maps = compute_undistortion_maps(paths, calibration)
    top, left = (height - SIZE) // 2, (width - SIZE) // 2
    _, intrinsics = center_crop(torch.empty(4, 1, height, width), torch.stack(intrinsics), (SIZE, SIZE))

    def frames(name):
        capture = cv2.VideoCapture(str(paths[name]), cv2.CAP_FFMPEG)
        try:
            for index in range(LAST_FRAME + 1):
                success, image = capture.read()
                if not success:
                    raise RuntimeError(f"Cannot decode frame {index} of {paths[name]}")
                image = cv2.remap(image, *maps[name], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[top:top + SIZE, left:left + SIZE]
        finally:
            capture.release()

    indices = list(range(LAST_FRAME + 1))
    save_scene(folder, {name: (indices, frames(name)) for name in paths}, 30,
               camera_ids=np.array(list(paths)), source_frame_numbers=np.tile(np.arange(LAST_FRAME + 1), (4, 1)),
               extrinsics=np.stack([calibration[name]["ext"] for name in paths]).astype(np.float32),
               intrinsics=intrinsics.numpy(), source_frames=min(counts))
    listing = folder.parent / "sequences_val.txt"
    names = listing.read_text().split() if listing.is_file() else []
    if folder.name not in names:
        listing.write_text("\n".join([*names, folder.name]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("n3dv", "exorecon"))
    parser.add_argument("source", type=Path, nargs="+", help="Raw N3DV scene folders or EgoExo4D take folders")
    parser.add_argument("--input-cameras", type=int, nargs=4, help="N3DV only (default: 5 10 15 20)")
    parser.add_argument("--target-camera", type=int, default=0, help="N3DV only: held-out camera")
    args = parser.parse_args()
    for source in args.source:
        source = source.resolve()
        folder = EXAMPLE / args.dataset / source.name
        if folder.exists():
            parser.error(f"{folder} already exists")
        if args.dataset == "n3dv":
            prepare_n3dv(source, folder, args.input_cameras, args.target_camera)
        else:
            prepare_exorecon(source, folder)
        print(f"Saved {folder}")


if __name__ == "__main__":
    main()
