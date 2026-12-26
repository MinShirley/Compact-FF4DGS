"""Ground-truth camera loss: every per-frame camera-head prediction vs the dataset cameras.

Training only; inference stays pose-free. The predictions are the encoder's raw per-frame
camera-head outputs (`EncoderOutput.camera_raw`, forward(return_camera_raw=True)) of every context
view of A, N and N+1, not the anchor rig used for rendering and not its K-detached copy: the FOV
term reaches the backbone through the frozen camera head.

Conventions (as the optional teacher conditioning, `normalize_condition_poses`):
- dataset `extrinsics` are c2w (Ego-Exo4D `T_world_cam`), OpenCV axes like the renderer's c2w;
  dataset `intrinsics` are normalised (fx / W, fy / H of the final, cropped image).

Mode "pairwise" (default): only relative values. For every view pair (i, j), R_i^T R_j and the
camera centre of j in camera i's frame are compared, each side in its own unit (divided by its own
mean distance between different cameras); no reference view, no world frame, no fitted scale.
Same-camera pairs of the static rig have GT identity, so per-frame predictions of a camera are also
pushed to agree over time and across chunks.

Mode "reference": GT is re-expressed relative to view 0 of the window (first view of the anchor =
the model's world frame), translations divided by the median distance from the reference camera to
the other cameras; predictions are compared directly (means over views):
- rot: geodesic angle (rad) of R_pred^T R_gt (atan2 form);
- trans: sum_xyz |s* t_pred - t_gt| (camera centres), s* = <t_pred, t_gt> / <t_pred, t_pred> over
  the views of the non-reference cameras, detached (scale-invariant: the network keeps its unit);
  one camera: no translation term.

Both modes: fov = |log fx_pred - log fx_gt| + |log fy_pred - log fy_gt| in pixels of the context
image; total = weight * (w_rot rot + w_trans trans + w_fov fov).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ff4dgs.geometry.camera import normalize_condition_poses
from ff4dgs.training.losses.base import Loss
from ff4dgs.utils.chunks import chunk_view_indices

_EPS = 1e-8


@dataclass
class LossCameraCfg:
    weight: float                 # 0.0: off (camera head not run on later chunks, nothing computed)
    w_rot: float = 1.0
    w_trans: float = 1.0
    w_fov: float = 1.0
    # "pairwise": relative poses of every view pair (i, j), each side in its own frame and its own
    # unit (no reference view, no world frame, no fitted scale). "reference": both relative to
    # view 0 with one fitted scale.
    mode: str = "pairwise"


CAMERA_LOSS_MODES = ("pairwise", "reference")


@dataclass
class LossCameraCfgWrapper:
    camera: LossCameraCfg


def rotation_angle(r_pred: Tensor, r_gt: Tensor) -> Tensor:
    """Geodesic angle (rad) between rotation matrices [..., 3, 3], atan2 form (finite gradient at 0)."""
    rel = r_pred.transpose(-1, -2) @ r_gt
    cos = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0
    skew = torch.stack((rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                        rel[..., 1, 0] - rel[..., 0, 1]), dim=-1)
    sin = (skew.square().sum(-1) + 1e-12).sqrt() / 2.0
    return torch.atan2(sin, cos)


def _focal_terms(pred_k: Tensor, gt_k_norm: Tensor, image_size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """fov term (sum of |log focal ratio| over x, y) and the mean focal error in %, both [B, V]."""
    h, w = image_size
    gt_f = torch.stack((gt_k_norm[..., 0, 0].float() * w, gt_k_norm[..., 1, 1].float() * h), dim=-1)
    pred_f = torch.stack((pred_k[..., 0, 0], pred_k[..., 1, 1]), dim=-1).float()
    fov = (pred_f.clamp_min(_EPS).log() - gt_f.clamp_min(_EPS).log()).abs().sum(-1)
    fov_pct = ((pred_f / gt_f.clamp_min(_EPS) - 1.0).abs().mean(-1)) * 100.0
    return fov, fov_pct


def camera_terms(pred_c2w: Tensor, pred_k: Tensor, gt_c2w_raw: Tensor, gt_k_norm: Tensor,
                 num_cameras: int, image_size: tuple[int, int],
                 groups: dict[str, list[int]] | None = None) -> dict[str, Tensor]:
    """Unweighted terms and monitoring metrics. pred: c2w [B, V, 4, 4] in the window frame, pixel
    K [B, V, 3, 3]; gt: dataset c2w and normalised K, camera-major views. `groups`: optional
    view subsets (e.g. anchor / later) for split monitoring metrics."""
    b, v = pred_c2w.shape[:2]
    frames = v // num_cameras
    assert frames * num_cameras == v, (v, num_cameras)
    gt_c2w = normalize_condition_poses(gt_c2w_raw.float(), num_cameras)
    pred_c2w = pred_c2w.float()
    angle = rotation_angle(pred_c2w[..., :3, :3], gt_c2w[..., :3, :3])              # [B, V]
    fov, fov_pct = _focal_terms(pred_k, gt_k_norm, image_size)                     # [B, V]

    t_pred, t_gt = pred_c2w[..., :3, 3], gt_c2w[..., :3, 3]
    if num_cameras > 1:
        other = torch.zeros(v, dtype=torch.bool, device=t_pred.device)
        other[frames:] = True                                                     # non-reference cameras
        with torch.no_grad():
            dot = (t_pred[:, other] * t_gt[:, other]).sum(dim=(1, 2))
            pp = t_pred[:, other].square().sum(dim=(1, 2))
            gg = t_gt[:, other].square().sum(dim=(1, 2))
            # Optimal positive scale; if prediction and GT point apart (dot <= 0), the norm ratio
            # keeps the scale positive; a vanishing prediction falls back to 1.
            ratio = (gg / pp.clamp_min(_EPS)).sqrt()
            scale = torch.where(dot > _EPS * pp.sqrt() * gg.sqrt(), dot / pp.clamp_min(_EPS), ratio)
            scale = torch.where(pp > 1e-12, scale, torch.ones_like(scale))
        trans = (scale[:, None, None] * t_pred - t_gt).abs().sum(-1)              # [B, V]
    else:
        scale = t_pred.new_ones(b)
        trans = t_pred.new_zeros(b, v)

    out = {
        "rot": angle.mean(), "trans": trans.mean(), "fov": fov.mean(),
        "rot_deg": angle.detach().mean() * (180.0 / math.pi),
        "fov_err_pct": fov_pct.detach().mean(),
        "trans_err": trans.detach().mean(),
        "scale": scale.detach().mean(),
    }
    for name, views in (groups or {}).items():
        if views:
            out[f"rot_deg_{name}"] = angle.detach()[:, views].mean() * (180.0 / math.pi)
            out[f"fov_err_pct_{name}"] = fov_pct.detach()[:, views].mean()
            out[f"trans_err_{name}"] = trans.detach()[:, views].mean()
    return out


def relative_poses(c2w: Tensor) -> tuple[Tensor, Tensor]:
    """Relative pose of every view pair: R_i^T R_j and camera centre j in camera i's frame,
    R_i^T (c_j - c_i). c2w [B, V, 4, 4] -> [B, V, V, 3, 3], [B, V, V, 3]; frame-independent."""
    r, c = c2w[..., :3, :3], c2w[..., :3, 3]
    r_t = r.transpose(-1, -2)
    rel_r = r_t[:, :, None] @ r[:, None]
    rel_t = (r_t[:, :, None] @ (c[:, None] - c[:, :, None])[..., None]).squeeze(-1)
    return rel_r, rel_t


def pairwise_terms(pred_c2w: Tensor, pred_k: Tensor, gt_c2w_raw: Tensor, gt_k_norm: Tensor,
                   num_cameras: int, image_size: tuple[int, int],
                   groups: dict[str, list[int]] | None = None) -> dict[str, Tensor]:
    """Relative-pose terms over all ordered view pairs i != j (same keys as camera_terms).

    rot: geodesic angle between predicted and GT R_i^T R_j. trans: L1 between the relative camera
    centres R_i^T (c_j - c_i), each side divided by its own mean relative distance over pairs of
    DIFFERENT cameras (scale-free; same-camera pairs of the static rig must then be ~0). With one
    camera there is no translation unit and no translation term. fov as in camera_terms."""
    b, v = pred_c2w.shape[:2]
    frames = v // num_cameras
    assert frames * num_cameras == v, (v, num_cameras)
    fov, fov_pct = _focal_terms(pred_k, gt_k_norm, image_size)                     # [B, V]
    pr, pt = relative_poses(pred_c2w.float())
    gr, gt = relative_poses(gt_c2w_raw.float())
    pair = ~torch.eye(v, dtype=torch.bool, device=pr.device)                       # i != j
    angle = rotation_angle(pr, gr)                                                  # [B, V, V]
    cam = torch.arange(v, device=pr.device) // frames
    cross = cam[:, None] != cam[None, :]
    if num_cameras > 1:
        unit_p = pt.norm(dim=-1)[:, cross].mean(-1).clamp_min(_EPS)                 # [B]
        unit_g = gt.norm(dim=-1)[:, cross].mean(-1).clamp_min(_EPS)
        trans = (pt / unit_p[:, None, None, None] - gt / unit_g[:, None, None, None]).abs().sum(-1)
        scale = (unit_g / unit_p).detach()
    else:
        trans = angle.new_zeros(angle.shape)
        scale = angle.new_ones(b)
    mean_pairs = lambda x: x[:, pair].mean()
    out = {
        "rot": mean_pairs(angle), "trans": mean_pairs(trans), "fov": fov.mean(),
        "rot_deg": mean_pairs(angle.detach()) * (180.0 / math.pi),
        "fov_err_pct": fov_pct.detach().mean(),
        "trans_err": mean_pairs(trans.detach()),
        "scale": scale.mean(),
    }
    for name, views in (groups or {}).items():
        if views:
            sel = torch.zeros(v, dtype=torch.bool, device=pr.device)
            sel[views] = True
            mask = pair & sel[None, :]                                                # pairs ending in the group
            out[f"rot_deg_{name}"] = angle.detach()[:, mask].mean() * (180.0 / math.pi)
            out[f"fov_err_pct_{name}"] = fov_pct.detach()[:, views].mean()
            out[f"trans_err_{name}"] = trans.detach()[:, mask].mean()
    return out


def chunk_groups(num_views: int, num_cameras: int, chunks) -> dict[str, list[int]]:
    """Views of the anchor chunk and of the later chunks (empty dict for one chunk)."""
    count = chunks if isinstance(chunks, int) else len(chunks)
    if count <= 1:
        return {}
    idx = chunk_view_indices(num_views, num_cameras, chunks)
    return {"anchor": sorted(idx[0]), "later": sorted(v for part in idx[1:] for v in part)}


class LossCamera(Loss[LossCameraCfg, LossCameraCfgWrapper]):
    """See the module docstring. LossComputer calls `terms` to log the sub-terms."""

    @property
    def active(self) -> bool:
        return self.cfg.weight > 0.0

    def terms(self, encoder_output, views: dict, num_cameras: int, chunks=None) -> dict[str, Tensor]:
        """{"loss/camera", "loss/camera_{rot,trans,fov}", "monitor/cam_*"} for `views` (the views
        the encoder saw: context in training, target in validation)."""
        raw = getattr(encoder_output, "camera_raw", None)
        if raw is None:
            raise ValueError("camera loss needs encoder forward(return_camera_raw=True)")
        if views.get("extrinsics") is None or views.get("intrinsics") is None:
            raise ValueError("camera loss needs the dataset extrinsics and intrinsics")
        if self.cfg.mode not in CAMERA_LOSS_MODES:
            raise ValueError(f"Unknown camera loss mode: {self.cfg.mode}")
        image_size = tuple(views["image"].shape[-2:])
        groups = chunk_groups(raw["extrinsic_c2w"].shape[1], num_cameras, chunks) if chunks is not None else {}
        terms_fn = pairwise_terms if self.cfg.mode == "pairwise" else camera_terms
        t = terms_fn(raw["extrinsic_c2w"], raw["intrinsic"], views["extrinsics"], views["intrinsics"],
                     num_cameras, image_size, groups)
        total = self.cfg.weight * (self.cfg.w_rot * t["rot"] + self.cfg.w_trans * t["trans"]
                                   + self.cfg.w_fov * t["fov"])
        out = {"loss/camera": total, "loss/camera_rot": t["rot"], "loss/camera_trans": t["trans"],
               "loss/camera_fov": t["fov"]}
        for key in ("rot_deg", "fov_err_pct", "trans_err", "scale"):
            out[f"monitor/cam_{key}"] = t[key]
        for key, value in t.items():
            if key.endswith(("_anchor", "_later")):
                out[f"monitor/cam_{key}"] = value
        return out

    def forward(self, prediction_context, prediction_target, batch, gaussians, depth_dict, global_step,
                warmup_steps: int = 0, encoder_output_context=None, distill_infos=None,
                visualization_cache=None) -> Tensor:
        device = prediction_target.color.device
        if not self.active:
            return torch.tensor(0.0, device=device)
        num_cameras = int(batch["num_cameras"][0])
        return self.terms(encoder_output_context, batch["context"], num_cameras, batch.get("num_chunks"))["loss/camera"]
