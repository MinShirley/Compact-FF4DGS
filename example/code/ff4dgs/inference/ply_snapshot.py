"""Write and re-render a static 3DGS PLY evaluated at one scene timestamp."""

from pathlib import Path

from gsplat import export_splats
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData
import torch

from ff4dgs.inference.runtime import write_json
from ff4dgs.model.intra_gs_select import take_sample
from ff4dgs.model.types import Gaussians


def _read_static_ply(path: Path, device) -> Gaussians:
    vertex = PlyData.read(path)["vertex"].data

    def columns(names):
        values = np.column_stack([vertex[name] for name in names])
        return torch.from_numpy(values).to(device)

    dc = columns([f"f_dc_{i}" for i in range(3)]).unsqueeze(-1)
    rest_names = sorted((name for name in vertex.dtype.names if name.startswith("f_rest_")),
                        key=lambda name: int(name.rsplit("_", 1)[1]))
    harmonics = (torch.cat((dc, columns(rest_names).reshape(len(vertex), 3, -1)), dim=-1)
                 if rest_names else dc)
    return Gaussians(
        means=columns(("x", "y", "z"))[None],
        harmonics=harmonics[None],
        opacities=columns(["opacity"]).squeeze(-1).sigmoid()[None],
        scales=columns([f"scale_{i}" for i in range(3)]).exp()[None],
        rotations=columns([f"rot_{i}" for i in range(4)])[None],
    )


def _save_comparison(path: Path, gt, reference, replay):
    height, width = gt.shape[-2:]
    header = 37
    canvas = Image.new("RGB", (width * 3, height + header), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=21)
    for index, (label, image) in enumerate(
        (("Ground truth", gt), ("FF4DGS render", reference), ("Reloaded PLY render", replay))
    ):
        x = width * index
        pixels = image.detach().float().clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        canvas.paste(Image.fromarray(pixels), (x, header))
        draw.text((x + 10, header // 2), label, fill="#101d33", font=font, anchor="lm")
    canvas.save(path)


@torch.no_grad()
def export_snapshot(output, scene, decoder, frame, timestamp, camera_id, c2w, intrinsics, gt):
    """Export the merged scene at a source frame and check its PLY round trip under the same camera."""
    if scene.gaussians.opacity_sh is not None:
        raise ValueError("3DGS PLY export requires scalar opacity.")
    active = scene.nonzero_opacity_gaussians(timestamp, decoder)
    if active.valid_mask is not None:
        active = take_sample(active, 0, active.valid_mask[0])
    count = active.means.shape[1]
    if count == 0:
        raise ValueError(f"No active Gaussians at frame {frame}.")
    time = timestamp.reshape(1, 1)
    c2w, intrinsics = c2w.reshape(1, 1, 4, 4), intrinsics.reshape(1, 1, 3, 3)
    reference = decoder(active, c2w, intrinsics, scene.image_shape, time).color[0, 0]
    moved = decoder.prepare_motion(active).transform_to_target_time(time, batch_idx=0)
    harmonics = active.harmonics[0].transpose(1, 2).float()
    limits = torch.finfo(torch.float32)
    opacities = moved["opacities"][0].float().clamp(limits.tiny, 1 - limits.eps / 2)
    stem = output / f"frame_{frame:04d}"
    ply_path = stem.with_suffix(".ply")
    export_splats(
        means=moved["means"][0].float(),
        scales=active.scales[0].float().clamp_min(limits.tiny).log(),
        quats=moved["rotations"][0].float(),
        opacities=torch.logit(opacities),
        sh0=harmonics[:, :1],
        shN=harmonics[:, 1:],
        format="ply",
        save_to=str(ply_path),
    )
    static = _read_static_ply(ply_path, timestamp.device)
    if static.means.shape[1] != count:
        raise RuntimeError(f"PLY retained {static.means.shape[1]} of {count} active Gaussians.")
    replay = decoder(static, c2w, intrinsics, scene.image_shape).color[0, 0]
    comparison = stem.with_name(stem.name + "_comparison.png")
    _save_comparison(comparison, gt, reference, replay)
    error = (reference - replay).abs()
    meta = {
        "frame": frame,
        "timestamp": float(timestamp),
        "gaussians": count,
        "ply": ply_path.name,
        "comparison": comparison.name,
        "camera": camera_id,
        "camera_to_world": c2w[0, 0].tolist(),
        "intrinsics_px": intrinsics[0, 0].tolist(),
        "image_shape": list(scene.image_shape),
        "background_rgb": decoder.background_color.tolist(),
        "comparison_mean_abs_rgb_error": float(error.mean()),
        "comparison_max_abs_rgb_error": float(error.max()),
    }
    write_json(stem.with_name(stem.name + "_camera.json"), meta)
    print(f"Saved {count:,} Gaussians to {ply_path}", flush=True)
    return meta
