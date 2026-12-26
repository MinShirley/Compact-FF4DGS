"""Utility functions for EgoExo4D preprocessing.

Covers calibration loading, intrinsics scaling, and writing undistorted
frames from multiple cameras into a single HDF5 file.
"""

import csv
from pathlib import Path

import numpy as np


def quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert a unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q)  # ensure unit quaternion
    x, y, z, w = q

    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),   2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),  2*(y*z - x*w)],
        [    2*(x*z - y*w),   2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def load_calibration(trajectory_dir: Path) -> dict | None:
    """Load camera calibration from gopro_calibs.csv.

    Returns a dict mapping each camera ID to its intrinsic matrix K,
    fisheye distortion coefficients, and camera-to-world extrinsic matrix.
    Returns None if the file does not exist.
    """
    csv_path = trajectory_dir / "gopro_calibs.csv"
    if not csv_path.exists():
        return None

    cameras = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cam_id = row["cam_uid"]

            # Intrinsic matrix — gopro_calibs stores [fx, fy, cx, cy] in intrinsics_0..3
            fx, fy, cx, cy = (float(row[f"intrinsics_{i}"]) for i in range(4))
            K = np.array([
                [fx,  0, cx],
                [ 0, fy, cy],
                [ 0,  0,  1],
            ], dtype=np.float64)

            # Fisheye distortion coefficients — intrinsics_4..7
            dist = np.array([float(row[f"intrinsics_{i}"]) for i in range(4, 8)], dtype=np.float64)

            # Camera-to-world pose assembled from quaternion rotation and translation
            rotation = quat_to_rotmat(
                float(row["qx_world_cam"]),
                float(row["qy_world_cam"]),
                float(row["qz_world_cam"]),
                float(row["qw_world_cam"]),
            )
            translation = np.array([
                float(row["tx_world_cam"]),
                float(row["ty_world_cam"]),
                float(row["tz_world_cam"]),
            ])
            extrinsic = np.eye(4, dtype=np.float64)
            extrinsic[:3, :3] = rotation
            extrinsic[:3,  3] = translation

            cameras[cam_id] = {"K": K, "dist": dist, "ext": extrinsic}

    return cameras if cameras else None


def scale_intrinsics(K: np.ndarray, video_width: int, video_height: int) -> np.ndarray:
    """Rescale an intrinsic matrix to match the actual video resolution.

    gopro_calibs.csv stores calibration values relative to the full sensor
    resolution (cx = width/2, cy = height/2). This rescales K so that fx, cx
    and fy, cy match the downscaled video dimensions.
    """
    K = K.copy()
    scale_x = video_width  / (2 * K[0, 2])   # 2*cx == full calibration width
    scale_y = video_height / (2 * K[1, 2])   # 2*cy == full calibration height
    K[0, [0, 2]] *= scale_x   # scale fx and cx
    K[1, [1, 2]] *= scale_y   # scale fy and cy
    return K
