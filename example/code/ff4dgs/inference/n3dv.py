"""Render a held-out N3DV camera after accumulating shared-boundary 4DGS chunks."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from ff4dgs.geometry.camera import normalize_condition_poses
from ff4dgs.inference.run import SequenceWriter
from ff4dgs.inference.runtime import build_model, load_configuration, seed_all, write_json
from ff4dgs.inference.stream import ConsistencyMemory, MergedScene, uses_fixed_anchor_pose
from ff4dgs.model.backbone.kv_cache import CHUNK_CACHE_POLICIES


def resize_geometry(source_height, source_width, height, width, mode="resize"):
    if mode == "resize":
        return width, height, 0, 0
    scale = max(height / source_height, width / source_width)
    rw, rh = round(source_width * scale), round(source_height * scale)
    return rw, rh, (rw - width) // 2, (rh - height) // 2


def load_cameras(scene: Path, height: int, width: int, mode="resize"):
    """LLFF poses_bounds stores [down, right, back]; return OpenCV c2w and pixel K.

    Inverse of the COLMAP-to-LLFF axis conversion in Fyusion/LLFF pose_utils.py.
    Pixel intrinsics follow the selected image resize/crop, with no camera-frame change.
    """
    rows = np.load(scene / "poses_bounds.npy")
    raw = rows[:, :15].reshape(-1, 3, 5)
    c2w = np.tile(np.eye(4), (len(rows), 1, 1))
    c2w[:, :3, :4] = raw[:, :, [1, 0, 2, 3]]
    c2w[:, :3, 2] *= -1
    k = np.tile(np.eye(3), (len(rows), 1, 1))
    k[:, 0, 0] = raw[:, 2, 4] * width / raw[:, 1, 4]
    k[:, 1, 1] = raw[:, 2, 4] * height / raw[:, 0, 4]
    k[:, 0, 2], k[:, 1, 2] = width / 2, height / 2
    if mode == "center-crop":
        for i in range(len(rows)):
            h, w, focal = raw[i, :, 4]
            rw, rh, left, top = resize_geometry(h, w, height, width, mode)
            k[i, 0, 0], k[i, 1, 1] = focal * rw / w, focal * rh / h
            k[i, 0, 2], k[i, 1, 2] = rw / 2 - left, rh / 2 - top
    return torch.from_numpy(c2w).float(), torch.from_numpy(k).float()


def chunk_frames(num_frames: int, size: int = 5, stride: int = 2):
    """Exactly `size` distinct inputs per chunk, with one shared boundary frame.

    The final short remainder is absorbed into the preceding chunk by spreading its requested
    inputs through the video end. This avoids padding duplicate times or a partial chunk.
    """
    if size < 2 or stride < 1 or num_frames < size:
        raise ValueError("need at least size frames, size >= 2 and stride >= 1")
    start, result = 0, []
    while start < num_frames - 1:
        end = min(start + (size - 1) * stride, num_frames - 1)
        if 0 < num_frames - 1 - end < size - 1:
            end = num_frames - 1
        frames = np.rint(np.linspace(start, end, size)).astype(int).tolist()
        if len(set(frames)) != size:
            raise ValueError("not enough distinct source frames for a complete final chunk")
        result.append(frames)
        start = end
    return result


def render_timeline(plan, origin_scale: float, parity: str = "all"):
    """Source frames 0..last to render ("even"/"odd": only that frame parity; inputs unchanged)."""
    if parity not in ("all", "even", "odd"):
        raise ValueError(f"unknown render parity {parity!r}")
    context_times = {t for chunk in plan for t in chunk}
    return [{"frame": t, "timestamp": t / origin_scale, "novel_time": t not in context_times}
            for t in range(plan[-1][-1] + 1)
            if parity == "all" or t % 2 == (parity == "odd")]


def fit_camera_similarity(source: torch.Tensor, target: torch.Tensor):
    """Fit one positive-scale Sim(3) from calibrated input centres to predicted centres.

    Only the held-out render camera is transformed; learned Gaussian outputs stay untouched.
    """
    x, y = source[:, :3, 3].double(), target[:, :3, 3].double()
    xm, ym = x.mean(0), y.mean(0)
    x0, y0 = x - xm, y - ym
    u, singular, vh = torch.linalg.svd(y0.T @ x0 / len(x))
    signs = torch.ones(3, dtype=x.dtype)
    signs[-1] = torch.det(u @ vh).sign()
    rotation = u @ torch.diag(signs) @ vh
    scale = (singular * signs).sum() / x0.square().sum(-1).mean().clamp_min(1e-12)
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("degenerate camera-centre alignment")
    translation = ym - scale * (rotation @ xm)
    return rotation.float(), scale.float(), translation.float()


def transform_cameras(c2w, rotation, scale, translation):
    out = c2w.clone()
    out[..., :3, :3] = rotation @ c2w[..., :3, :3]
    out[..., :3, 3] = scale * (rotation @ c2w[..., :3, 3, None]).squeeze(-1) + translation
    return out


def summarize_psnr(rows):
    """Average per-frame PSNR in dB, with context and unseen times kept separate."""
    result = {}
    for name, selected in (
        ("all", rows),
        ("novelview_context", [r for r in rows if not r["novel_time"]]),
        ("novelview_noveltime", [r for r in rows if r["novel_time"]]),
    ):
        result[name] = {"frames": len(selected),
                        "mean_psnr_db": float(np.mean([r["psnr_db"] for r in selected])) if selected else None}
    for name, selected in (("all", rows),
                           ("novelview_context", [r for r in rows if not r["novel_time"]]),
                           ("novelview_noveltime", [r for r in rows if r["novel_time"]])):
        for metric in ("ssim", "lpips", "lpips_alex"):
            if selected and metric in selected[0]:
                result[name]["mean_" + metric] = float(np.mean([r[metric] for r in selected]))
    return result


def write_psnr_overlays(output, summary):
    """Keep clean videos and add separately named copies with each split's mean PSNR."""
    import subprocess

    videos = [(output / name / "videos" / "camera_00.mp4", values, "Render")
              for name, values in summary.items() if values["frames"]]
    videos.append((output / "comparison_gt_render.mp4", summary["all"], "GT left / render right"))
    outputs = []
    for source, values, label in videos:
        text = f"{label} | Mean PSNR {values['mean_psnr_db']:.2f} dB"
        target = source.with_stem(source.stem + "_psnr")
        # A separate header leaves every evaluated pixel visible and unchanged below it.
        filters = ("pad=iw:ih+36:0:36:black,"
                   f"drawtext=text='{text}':fontcolor=white:fontsize=16:x=(w-tw)/2:y=9")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                        "-threads", "2", "-i", str(source), "-vf", filters,
                        "-an", "-c:v", "libx264", "-threads", "2", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)], check=True)
        outputs.append(str(target.relative_to(output)))
    return outputs


class VideoReader:
    def __init__(self, scene, cameras, height, width, mode="resize"):
        self.mode = mode
        import cv2

        self.cv2, self.height, self.width = cv2, height, width
        self.captures, self.positions, self.last_images = {}, {}, {}
        for camera in cameras:
            cap = cv2.VideoCapture(str(scene / f"cam{camera:02d}.mp4"), cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_N_THREADS, 2])
            if not cap.isOpened():
                raise RuntimeError(f"cannot open cam{camera:02d}.mp4")
            self.captures[camera], self.positions[camera] = cap, -1
        self.frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in self.captures.values())
        self.fps = float(next(iter(self.captures.values())).get(cv2.CAP_PROP_FPS))

    def read(self, camera, frame):
        cv2, cap = self.cv2, self.captures[camera]
        if frame == self.positions[camera] and camera in self.last_images:
            return self.last_images[camera]
        if not 0 <= frame - self.positions[camera] <= 8 or frame == self.positions[camera]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            self.positions[camera] = frame - 1
        while self.positions[camera] < frame:
            ok, image = cap.read()
            self.positions[camera] += 1
            if not ok:
                raise RuntimeError(f"decode failed: camera={camera}, frame={frame}")
        rh0, rw0 = image.shape[:2]
        rw, rh, left, top = resize_geometry(rh0, rw0, self.height, self.width, self.mode)
        image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
        image = image[top:top + self.height, left:left + self.width]
        result = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        self.last_images[camera] = result
        return result

    def close(self):
        for cap in self.captures.values():
            cap.release()


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--input-cameras", type=int, nargs="+", default=[5, 10, 15, 20])
    parser.add_argument("--target-camera", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--config-file", type=Path, help="Use a saved effective evaluation config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=336)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--frames-per-chunk", type=int, default=5)
    parser.add_argument("--input-stride", type=int, default=2)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--cache-policy", choices=CHUNK_CACHE_POLICIES, default="anchor_previous",
                        help="Retain all, anchor + previous, anchor only, previous only, or no cross-chunk KV")
    parser.add_argument("--seed", type=int, default=111123)
    parser.add_argument("--memory-fraction", type=float, default=0.10)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--psnr-overlay", action="store_true",
                        help="Also write *_psnr.mp4 with the corresponding split's average PSNR above the image")
    parser.add_argument("--render-parity", choices=("all", "even", "odd"), default="all",
                        help="Render only this source-frame parity (with stride 2, even frames are mostly "
                             "context times); the chunk plan is unchanged")
    parser.add_argument("--no-png", action="store_true", help="Videos and metrics only, no PNG frames")
    parser.add_argument("--min-opacity", type=float, default=0.0,
                        help="After merging, drop Gaussians whose base opacity is below this (0: keep all)")
    parser.add_argument("--camera-id-mapping", choices=("row", "filename"), default="row")
    parser.add_argument("--preprocess", choices=("resize", "center-crop"), default="resize")
    parser.add_argument("--last-input-frame", type=int)
    parser.add_argument("--metric-start", type=int, default=0)
    parser.add_argument("--metric-end", type=int)
    parser.add_argument("--own-chunk", action="store_true", help="Render each frame with its own chunk only, including EPA")
    parser.add_argument("--epa", action="store_true", help="Fit cam0 pose once at source frame 1; frozen GS/K, Adam 100 steps")
    parser.add_argument("--lpips-alex", action="store_true", help="Also score AlexNet LPIPS on original RGB tensors")
    parser.add_argument("--no-video", action="store_true", help="Skip all MP4 writing")
    parser.add_argument("--full-metrics", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args(argv)
    if len(set(args.input_cameras)) != len(args.input_cameras) or args.target_camera in args.input_cameras:
        parser.error("input cameras must be unique and exclude the held-out camera")
    if not 0 < args.memory_fraction <= 1:
        parser.error("memory fraction must be within (0, 1]")
    return args


def align_pose_epa(model, scene, camera, intrinsics, gt, timestamp, image_shape, output):
    """One frozen-scene photometric pose fit, reused for the entire timeline."""
    from ff4dgs.geometry.camera import mat_to_quat, quat_to_mat
    from ff4dgs.inference.stream import map_gaussians
    from ff4dgs.training.logger.metrics_logger import compute_psnr

    model.requires_grad_(False)
    initial = camera.detach().clone()
    ks = intrinsics.detach()[None, None]
    ts = torch.tensor([[timestamp]], device=camera.device)
    active = map_gaussians(scene.nonzero_opacity_gaussians(ts.reshape(()), model.decoder), lambda x: x.detach())
    gt = gt.detach().to(camera.device)[None, None]
    with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
        quats = mat_to_quat(initial[:3, :3]).clone().detach().requires_grad_(True)
        trans = initial[:3, 3].clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([quats, trans], lr=1e-4)

        def pose():
            refined = torch.zeros_like(initial)
            refined[:3, :3] = quat_to_mat(quats / quats.norm(dim=-1, keepdim=True))
            refined[:3, 3] = trans
            refined[3, 3] = 1.0
            return refined

        losses = []
        with torch.no_grad():
            before = model.decoder(active, initial[None, None], ks, image_shape, ts).color
            before_psnr = float(compute_psnr(gt.flatten(0, 1), before.flatten(0, 1))[0])
        for step in range(100):
            optimizer.zero_grad(set_to_none=True)
            rendered = model.decoder(active, pose()[None, None], ks, image_shape, ts).color
            loss = torch.nn.functional.mse_loss(rendered, gt)
            loss.backward()
            if quats.grad is None or trans.grad is None or not all(
                    torch.isfinite(x).all() for x in (loss, quats.grad, trans.grad)):
                raise RuntimeError("EPA pose gradients missing or nonfinite")
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step + 1) % 20 == 0:
                print(f"EPA {step + 1}/100 MSE={losses[-1]:.8f}", flush=True)
        refined = pose().detach()
    with torch.no_grad():
        after = model.decoder(active, refined[None, None], ks, image_shape, ts).color
        after_psnr = float(compute_psnr(gt.flatten(0, 1), after.flatten(0, 1))[0])
    cosine = ((initial[:3, :3].T @ refined[:3, :3]).trace() - 1) / 2
    stats = {"source_frame": 1, "steps": 100, "lr": 1e-4, "optimizer": "Adam",
             "loss": "MSE", "frame1_psnr_before": before_psnr, "frame1_psnr_after": after_psnr,
             "rotation_delta_deg": float(cosine.clamp(-1, 1).acos().rad2deg()),
             "translation_delta": float((refined[:3, 3] - initial[:3, 3]).norm()),
             "initial_c2w": initial.cpu().tolist(), "refined_c2w": refined.cpu().tolist(),
             "losses": losses, "pose_only_gradients": True,
             "final_pose": "normalized quaternion after all 100 optimizer updates"}
    torch.save({"initial_c2w": initial.cpu(), "refined_c2w": refined.cpu(),
                "intrinsics": intrinsics.detach().cpu()}, output / "epa_cameras.pt")
    write_json(output / "epa.json", stats)
    return refined, stats


def open_n3dv_scene(args):
    """Return the camera tensors indexed by the reader's camera IDs."""
    c2w, ks = load_cameras(args.scene_root, args.height, args.width, args.preprocess)
    camera_ids = [int(p.stem[3:]) for p in sorted(args.scene_root.glob("cam*.mp4"))]
    if args.camera_id_mapping == "filename":
        if len(camera_ids) != len(c2w):
            raise ValueError("video/calibration camera counts differ")
        lookup = {camera: row for row, camera in enumerate(camera_ids)}
        # Keep all downstream tensors indexed by physical camera filename ID.
        order = [lookup.get(camera, 0) for camera in range(max(camera_ids) + 1)]
        c2w, ks = c2w[order], ks[order]
        if any(c not in lookup for c in args.input_cameras + [args.target_camera]):
            raise ValueError("requested camera filename missing")
    if max(args.input_cameras + [args.target_camera]) >= len(c2w):
        raise ValueError("camera index outside poses_bounds.npy")
    reader = VideoReader(args.scene_root, args.input_cameras + [args.target_camera], args.height, args.width, args.preprocess)
    return c2w, ks, reader, camera_ids


def main(argv=None, *, open_scene=open_n3dv_scene, snapshot_frame=None):
    args = parse(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    seed_all(args.seed)
    torch.set_num_threads(2)
    # Bound allocator growth when sharing an assigned GPU with the existing training run.
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    raw, cfg = load_configuration(args, test_stage=True)
    from omegaconf import OmegaConf
    # Static sharing saves render allocations (opacity SH follows the run config).
    cfg.model.decoder.reuse_static_attributes = True
    OmegaConf.update(raw, "model.decoder.reuse_static_attributes", True, force_add=True)
    OmegaConf.save(raw, args.output / "config.yaml")
    c2w, ks, reader, camera_ids = open_scene(args)
    if args.last_input_frame is not None and not 0 <= args.last_input_frame < reader.frames:
        raise ValueError("last input frame outside source video")
    plan = chunk_frames(reader.frames if args.last_input_frame is None else args.last_input_frame + 1, args.frames_per_chunk, args.input_stride)
    if args.max_chunks:
        plan = plan[:args.max_chunks]
    report = {
        "camera_id_mapping": args.camera_id_mapping, "calibration_row_camera_ids": camera_ids,
        "preprocess": args.preprocess, "metric_start": args.metric_start, "metric_end": args.metric_end,
        "lpips_alex_enabled": args.lpips_alex, "save_video": not args.no_video,
        "full_metrics": args.full_metrics, "epa_enabled": args.epa,
        "scene": str(args.scene_root.resolve()), "input_cameras": args.input_cameras,
        "target_camera": args.target_camera, "source_frames": reader.frames, "source_fps": reader.fps,
        "image_shape": [args.height, args.width], "context_frames_per_chunk": args.frames_per_chunk,
        "overlap_frames": 1, "input_stride": args.input_stride, "chunk_frame_offsets": plan,
        "cache_policy": args.cache_policy,
        "conditioning": None,  # set once the model is built
        "target_alignment": "one Sim3 from input calibration to the first chunk's predicted input cameras",
        "own_chunk": args.own_chunk,
        "rendering": "Render each frame with its own chunk" if args.own_chunk else f"encode all chunks first; merge all Gaussians; render fixed camera {args.target_camera} at each time; "
                     "discard only exactly-zero effective temporal opacity",
        "render_parity": args.render_parity, "save_png": not args.no_png,
        "memory_fraction": args.memory_fraction, "chunks_completed": 0, "rendered_frames": 0,
        "complete": False,
    }
    write_json(args.output / "run.json", report)
    try:
        if snapshot_frame is not None and not plan[0][0] <= snapshot_frame <= plan[-1][-1]:
            raise ValueError(f"PLY frame {snapshot_frame} is outside the reconstructed sequence.")
        model, checkpoint = build_model(cfg, args.checkpoint)
        report["checkpoint"] = checkpoint
        report["opacity_sh"] = {"config_enabled": bool(cfg.model.encoder.gaussian_adapter.use_opacity_sh),
                                "mode": model.decoder.cfg.opacity_sh_mode, "decoder_apply_calls": 0}
        original_apply_opacity_sh = model.decoder._apply_opacity_sh
        def tracked_apply_opacity_sh(*positional, **keywords):
            report["opacity_sh"]["decoder_apply_calls"] += 1
            return original_apply_opacity_sh(*positional, **keywords)
        model.decoder._apply_opacity_sh = tracked_apply_opacity_sh
        fixed = uses_fixed_anchor_pose(model)
        report["conditioning"] = ("none: fixed_anchor_pose, the first chunk's per-camera mean rig is every "
                                  "chunk's input camera" if fixed else
                                  "fixed dataset cameras of input views only, normalized by camera encoder")
        device = next(model.parameters()).device
        memory, scene = ConsistencyMemory(policy=args.cache_policy), MergedScene()
        inputs = torch.tensor(args.input_cameras)
        target = args.target_camera
        condition = normalize_condition_poses(c2w[inputs][None], len(inputs)).to(device)
        input_ks = ks[inputs][None].to(device)
        origin_scale = float(cfg.dataset[0].exo4d_otf.view_sampler.timestamp_scale_frames)
        start = time.monotonic()
        with torch.no_grad():
            for index, frames in enumerate(plan):
                f = len(frames)
                images = torch.stack([reader.read(c, t) for c in args.input_cameras for t in frames])[None].to(device)
                offsets = torch.tensor(frames, dtype=torch.float32, device=device).repeat(len(inputs))[None]
                batch = {"context": {"image": images, "temporal_frame": offsets, "timestamp": offsets / origin_scale},
                         "num_cameras": [len(inputs)], "timestamp_scale_frames": [origin_scale]}
                encoded = memory.encode(model, batch, None if fixed else
                                        (condition.repeat_interleave(f, 1), input_ks.repeat_interleave(f, 1)))
                if index == 0:
                    predicted = encoded.camera_pose["extrinsic_c2w"][0, ::f].cpu()
                    rotation, scale, translation = fit_camera_similarity(c2w[inputs], predicted)
                    render_camera = transform_cameras(c2w[target], rotation, scale, translation).to(device)
                    aligned = transform_cameras(c2w[inputs], rotation, scale, translation)
                    centre_error = (aligned[:, :3, 3] - predicted[:, :3, 3]).norm(dim=-1)
                    cosine = ((aligned[:, :3, :3].mT @ predicted[:, :3, :3]).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
                    report["alignment"] = {"scale": float(scale), "rotation": rotation.tolist(),
                                           "translation": translation.tolist(), "centre_error": centre_error.tolist(),
                                           "rotation_error_deg": cosine.clamp(-1, 1).acos().rad2deg().tolist()}
                    torch.save({"input_predictions": predicted, "target_c2w": render_camera.cpu(),
                                "target_K": ks[target], "input_calibration": c2w[inputs]}, args.output / "cameras.pt")
                scene.append(encoded, batch, render_end=frames[-1])
                report["chunks_completed"] = index + 1
                report["memory_after"] = memory.snapshot()
                report["gaussians_per_chunk"] = scene.counts
                if encoded.intra_gs_selection_stats is not None:
                    report.setdefault("intra_gs_selection", []).append(encoded.intra_gs_selection_stats)
                report["encoding_seconds"] = time.monotonic() - start
                write_json(args.output / "run.json", report)
                print(f"encode {index + 1}/{len(plan)} frames={frames} GS={scene.counts[-1]} "
                      f"allocated={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
                del encoded, batch, images
            truncations_kept = getattr(memory, "truncations", None)
            del memory
            model.encoder.to("cpu")
            torch.cuda.empty_cache()
            scene.merge(device)
            g = scene.gaussians
            report["opacity_sh"]["coefficients_present"] = g.opacity_sh is not None
            if g.opacity_sh is not None:
                lo, hi = torch.aminmax(g.opacity_sh)
                report["opacity_sh"].update(coefficient_shape=list(g.opacity_sh.shape),
                    nonzero_coefficients=int(torch.count_nonzero(g.opacity_sh)),
                    min_coefficient=float(lo), max_coefficient=float(hi))
            op = g.opacities[0] if g.valid_mask is None else g.opacities[0][g.valid_mask[0]]
            report["opacity_below"] = {str(x): float((op < x).float().mean()) for x in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)}
            truncations = truncations_kept
            if truncations:   # bank-stage truncation (train.temporal_bank_truncate): apply end times by GS id
                scene.apply_end_times(truncations)
                report["truncation"] = {"events": len(truncations)}
            if args.min_opacity > 0:
                from ff4dgs.model.intra_gs_select import compact_batch
                keep = g.opacities[0] >= args.min_opacity
                if g.valid_mask is not None:
                    keep &= g.valid_mask[0]
                report["opacity_prune"] = {"min_opacity": args.min_opacity, "before": int(op.numel()),
                                           "after": int(keep.sum())}
                scene.gaussians = compact_batch(g, [keep])
                if args.own_chunk:
                    scene.counts = [int(part.sum()) for part in keep.split(scene.counts)]
                print(f"opacity prune < {args.min_opacity}: {op.numel()} -> {int(keep.sum())} GS", flush=True)
            if args.epa:
                render_camera, report["epa"] = align_pose_epa(
                    model, scene.chunk_at_frame(1) if args.own_chunk else scene, render_camera, ks[target].to(device), reader.read(target, 1),
                    1 / origin_scale, (args.height, args.width), args.output)
                write_json(args.output / "run.json", report)
            context_times = {t for chunk in plan for t in chunk}
            end = plan[-1][-1]
            timeline = render_timeline(plan, origin_scale, args.render_parity)
            timeline = [x for x in timeline if x["frame"] >= args.metric_start
                        and (args.metric_end is None or x["frame"] <= args.metric_end)]
            write_json(args.output / "timeline.json", timeline)
            report["total_gaussians"] = sum(scene.counts)
            report["context_times"] = sorted(context_times)
            report["novel_times"] = [x["frame"] for x in timeline if x["novel_time"]]
            write_json(args.output / "run.json", report)
            if snapshot_frame is not None:
                from ff4dgs.inference.ply_snapshot import export_snapshot

                frame_scene = scene.chunk_at_frame(snapshot_frame) if args.own_chunk else scene
                timestamp = torch.tensor(snapshot_frame / origin_scale, device=device)
                report["snapshot"] = export_snapshot(
                    args.output, frame_scene, model.decoder, snapshot_frame, timestamp,
                    f"cam{target:02d}", render_camera, ks[target].to(device),
                    reader.read(target, snapshot_frame),
                )
                report.update(complete=True, rendered_frames=1, total_seconds=time.monotonic() - start)
                write_json(args.output / "run.json", report)
                return
            print(f"merged {sum(scene.counts)} GS; rendering {len(timeline)} frames of cam{target:02d}", flush=True)
            from PIL import Image
            import imageio.v2 as imageio
            render_fps = reader.fps / (1 if args.render_parity == "all" else 2)
            compare = None if args.no_video else imageio.get_writer(args.output / "comparison_gt_render.mp4", fps=render_fps,
                                        codec="libx264", quality=8, macro_block_size=1, ffmpeg_log_level="error")
            frame_metrics = []
            try:
                png = not args.no_png
                with SequenceWriter(args.output / "all", 1, video=not args.no_video, fps=render_fps, png=png) as all_writer, \
                     SequenceWriter(args.output / "novelview_context", 1, video=not args.no_video, fps=reader.fps / args.input_stride, png=png) as ctx_writer, \
                     SequenceWriter(args.output / "novelview_noveltime", 1, video=not args.no_video, fps=reader.fps / args.input_stride, png=png) as novel_writer:
                    for rendered_count, item in enumerate(timeline, 1):
                        t = item["frame"]
                        frame_scene = scene.chunk_at_frame(t) if args.own_chunk else scene
                        active = frame_scene.nonzero_opacity_gaussians(torch.tensor(t / origin_scale, device=device), model.decoder)
                        color = model.decoder(active, render_camera[None, None], ks[target:target + 1][None].to(device),
                                              (args.height, args.width), torch.tensor([[t / origin_scale]], device=device)).color
                        if not args.no_video or png:
                            all_writer.append(color)
                            (novel_writer if item["novel_time"] else ctx_writer).append(color)
                        gt = reader.read(target, t)
                        rendered = color[0, 0].float().cpu().clamp(0, 1)
                        from ff4dgs.training.logger.metrics_logger import compute_psnr, compute_ssim, compute_lpips
                        metric = {"frame": t, "novel_time": item["novel_time"],
                                  "psnr_db": float(compute_psnr(gt[None], rendered[None])[0])}
                        if args.full_metrics:
                            metric["ssim"] = float(compute_ssim(gt[None], rendered[None])[0])
                            metric["lpips"] = float(compute_lpips(gt[None].to(device), rendered[None].to(device))[0])
                        if args.lpips_alex:
                            from ff4dgs.training.logger.metrics_logger import compute_lpips_alex
                            metric["lpips_alex"] = float(compute_lpips_alex(
                                gt[None].to(device).clamp(0, 1), rendered[None].to(device).clamp(0, 1))[0])
                        frame_metrics.append(metric)
                        pair = torch.cat((gt, rendered), dim=-1).permute(1, 2, 0).mul(255).round().byte().numpy()
                        if compare is not None:
                            compare.append_data(pair)
                        if png and t in (0, 1, 75, 149, 225, end):
                            Image.fromarray(pair).save(args.output / f"comparison_{t:04d}.png")
                        report["rendered_frames"] = rendered_count
                        if rendered_count % 20 == 0 or rendered_count == len(timeline):
                            write_json(args.output / "run.json", report)
                            print(f"render {rendered_count}/{len(timeline)}; active_GS={active.means.shape[1]}", flush=True)
                        del active, color
            finally:
                if compare is not None:
                    compare.close()
        report["metrics"] = summarize_psnr(frame_metrics)
        if args.epa:
            report["metrics"]["novelview_noveltime_exclude_frame1"] = summarize_psnr(
                [r for r in frame_metrics if r["frame"] != 1])["novelview_noveltime"]
        write_json(args.output / "metrics.json", {
            "protocol": "Processed-image RGB [0,1], before PNG/video encoding; "
                        "arithmetic mean of per-frame PSNR in dB versus resized cam00 GT",
            "summary": report["metrics"], "per_frame": frame_metrics,
        })
        if args.psnr_overlay:
            report["psnr_videos"] = write_psnr_overlays(args.output, report["metrics"])
        print(f"PSNR: {report['metrics']}", flush=True)
        report["complete"] = True
        report["total_seconds"] = time.monotonic() - start
        report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        write_json(args.output / "run.json", report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        write_json(args.output / "run.json", report)
        raise
    finally:
        reader.close()


if __name__ == "__main__":
    main()
