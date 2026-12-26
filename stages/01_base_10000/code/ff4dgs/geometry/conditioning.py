"""Choose one teacher-predicted static rig using dataset camera geometry."""

import math

import torch
from torch import Tensor

from ff4dgs.geometry.camera import normalize_intrinsics, static_reference_poses


@torch.no_grad()
def select_teacher_rig(
    c2w: Tensor,
    intrinsics: Tensor,
    gt_c2w: Tensor,
    gt_intrinsics: Tensor,
    temporal_frame: Tensor,
    num_cameras: int,
    image_shape: tuple[int, int],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Select the lowest-error common time, then repeat its actual teacher predictions.

    Inputs are camera-major; teacher K is in pixels, dataset K is normalized. All cameras
    must share frame offsets. Pairwise camera transforms remove the world-frame gauge.
    One median GT/teacher baseline ratio over the WHOLE window supplies the translation
    scale for scoring only (never a separate fit per time, never a correction of outputs).

    Score = worst pairwise rotation error (radians) + worst translation error / median GT
    baseline + worst camera's mean relative intrinsic error. The intrinsic components are
    (fx, fy, cx, cy), normalized by (GT fx, GT fy, GT fx, GT fy). A bad camera therefore
    cannot be hidden by averaging over good cameras. Ties choose the earliest input time.
    With one camera only intrinsics are observable after removing the pose gauge.
    Non-finite rigs and non-positive focal lengths are excluded; no valid rig is an error.
    """
    b, views = c2w.shape[:2]
    if num_cameras < 1 or views == 0 or views % num_cameras:
        raise ValueError("teacher conditioning needs rectangular camera-major views")
    frames = views // num_cameras
    if (c2w.shape != (b, views, 4, 4) or gt_c2w.shape != c2w.shape
            or intrinsics.shape != (b, views, 3, 3) or gt_intrinsics.shape != intrinsics.shape
            or temporal_frame.shape != (b, views)):
        raise ValueError("teacher conditioning camera, intrinsic and frame shapes do not match")
    times = temporal_frame.reshape(b, num_cameras, frames)
    if not torch.isfinite(times).all() or not torch.equal(times, times[:, :1].expand_as(times)):
        raise ValueError("teacher conditioning requires synchronized frame offsets across cameras")

    def by_time(x):
        return x.float().reshape(b, num_cameras, frames, *x.shape[2:]).transpose(1, 2)

    pred, gt = by_time(c2w), by_time(gt_c2w)
    h, w = image_shape
    pred_k = by_time(normalize_intrinsics(intrinsics.float(), w, h))
    gt_k = by_time(gt_intrinsics)
    valid = (torch.isfinite(pred).all(dim=(-1, -2, -3))
             & torch.isfinite(gt).all(dim=(-1, -2, -3))
             & torch.isfinite(pred_k).all(dim=(-1, -2, -3))
             & torch.isfinite(gt_k).all(dim=(-1, -2, -3)))
    for k in (pred_k, gt_k):
        valid &= (k[..., 0, 0] > 0).all(-1) & (k[..., 1, 1] > 0).all(-1)
    if not valid.any(dim=1).all():
        raise ValueError("teacher conditioning has no valid common-time camera rig")

    intrinsic_error = torch.stack([
        (pred_k[..., 0, 0] - gt_k[..., 0, 0]).abs() / gt_k[..., 0, 0],
        (pred_k[..., 1, 1] - gt_k[..., 1, 1]).abs() / gt_k[..., 1, 1],
        (pred_k[..., 0, 2] - gt_k[..., 0, 2]).abs() / gt_k[..., 0, 0],
        (pred_k[..., 1, 2] - gt_k[..., 1, 2]).abs() / gt_k[..., 1, 1],
    ], dim=-1).mean(-1).amax(-1)
    rotation_error = intrinsic_error.new_zeros(b, frames)
    translation_error = intrinsic_error.new_zeros(b, frames)
    scale = intrinsic_error.new_ones(b)
    if num_cameras > 1:
        # Both directions avoid favoring any particular reference camera.
        i, j = torch.triu_indices(num_cameras, num_cameras, offset=1, device=c2w.device)
        i, j = torch.cat((i, j)), torch.cat((j, i))

        def relative(rig):
            inverse_rotation = rig[:, :, i, :3, :3].transpose(-1, -2)
            rotation = inverse_rotation @ rig[:, :, j, :3, :3]
            delta = rig[:, :, j, :3, 3] - rig[:, :, i, :3, 3]
            translation = (inverse_rotation @ delta[..., None]).squeeze(-1)
            return rotation, translation

        pred_r, pred_t = relative(pred)
        gt_r, gt_t = relative(gt)
        cosine = ((gt_r.transpose(-1, -2) @ pred_r).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
        rotation_error = cosine.clamp(-1, 1).acos().amax(-1)
        pred_length, gt_length = pred_t.norm(dim=-1), gt_t.norm(dim=-1)
        usable = valid[..., None] & (pred_length > 1e-8) & (gt_length > 1e-8)
        ratios = torch.where(usable, gt_length / pred_length, float("nan"))
        scale = ratios.flatten(1).nanmedian(dim=1).values.nan_to_num(nan=1.0)
        gt_lengths = torch.where(valid[..., None] & (gt_length > 1e-8), gt_length, float("nan"))
        baseline = gt_lengths.flatten(1).nanmedian(dim=1).values
        observable = torch.isfinite(baseline)
        baseline = baseline.nan_to_num(nan=1.0)
        translation_error = ((scale[:, None, None, None] * pred_t - gt_t).norm(dim=-1)
                             / baseline[:, None, None]).amax(-1)
        translation_error = torch.where(observable[:, None], translation_error, 0.0)

    score = (rotation_error + translation_error + intrinsic_error).masked_fill(~valid, float("inf"))
    if not torch.isfinite(score).any(dim=1).all():
        raise ValueError("teacher conditioning has no finite camera-rig comparison score")
    time_index = score.argmin(dim=1)
    rows = torch.arange(b, device=c2w.device)
    selected = {
        "time_index": time_index,
        "frame": times[:, 0][rows, time_index],
        "score": score[rows, time_index],
        "rotation_deg": rotation_error[rows, time_index] * (180.0 / math.pi),
        "translation_rel": translation_error[rows, time_index],
        "intrinsics_rel": intrinsic_error[rows, time_index],
        "gt_per_teacher_scale": scale,
    }
    poses, ks = static_reference_poses(c2w, intrinsics, num_cameras, time_index=time_index)
    return poses, ks, selected
