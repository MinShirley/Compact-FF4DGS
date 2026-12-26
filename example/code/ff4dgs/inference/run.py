"""Streaming EXO4D scene inference: anchor + previous-chunk KV memory, then one merged Gaussian scene.

Run with: python -m ff4dgs.inference.run --help
"""
import argparse
from dataclasses import fields
from pathlib import Path

from ff4dgs.inference.runtime import (
    add_common_arguments, build_model, close_dataset, config_source, create_dataset, load_configuration,
    parse_arguments, positive, seed_all, select_scenes, to_device, write_json,
)


class SequenceWriter:
    """Incremental per-camera PNG frames (root/frames/camera_XX/NNNNNN.png) and/or MP4 (root/videos)."""

    def __init__(self, root, num_cameras, *, video=False, fps=30.0, png=True):
        self.root = Path(root)
        self.num_cameras, self.video, self.fps, self.png = num_cameras, video, fps, png
        self.writers = {}
        self.counts = [0] * num_cameras

    def append(self, images):
        """images: [1, cameras * frames, 3, H, W], camera-major."""
        import imageio.v2 as imageio
        import torch
        from PIL import Image

        frames = (images[0].detach().float().cpu().clamp(0, 1).permute(0, 2, 3, 1) * 255).round().to(torch.uint8).numpy()
        per_camera = len(frames) // self.num_cameras
        for camera in range(self.num_cameras):
            for frame in frames[camera * per_camera:(camera + 1) * per_camera]:
                if self.png:
                    folder = self.root / "frames" / f"camera_{camera:02d}"
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frame).save(folder / f"{self.counts[camera]:06d}.png")
                if self.video:
                    if camera not in self.writers:
                        (self.root / "videos").mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        self.writers[camera] = imageio.get_writer(
                            self.root / "videos" / f"camera_{camera:02d}.mp4", format="FFMPEG", fps=self.fps,
                            codec="libx264", quality=8, macro_block_size=1, ffmpeg_log_level="error",
                            pixelformat="yuv420p" if h % 2 == 0 and w % 2 == 0 else "yuv444p")
                    self.writers[camera].append_data(frame)
                self.counts[camera] += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--frames-per-chunk", type=positive, default=5,
                        help="Context frames per camera per chunk, including the shared boundary frame")
    parser.add_argument("--input-stride", "--stride", type=positive, default=2, help="Source-frame stride of inputs")
    parser.add_argument("--mode", choices=("free", "cond", "both"), default="cond",
                        help="cond (default): own DA3 predicts fixed camera conditions from the anchor. "
                             "Models with fixed_anchor_pose take no conditions: one 'fixed' pass")
    parser.add_argument("--pose-bootstrap", choices=("first-time", "chunk"), default="first-time",
                        help="Own DA3 sees the anchor's first time only (default) or its entire chunk")
    parser.add_argument("--save-gaussians", action="store_true", help="Also save 4D Gaussian tensors (large)")
    parser.add_argument("--max-chunks", type=int, default=0, help="0 processes the entire scene")
    parser.add_argument("--start-chunk", type=positive, default=1,
                        help="First source chunk, counted from 1; fresh KV anchor and pose bootstrap")
    parser.add_argument("--render-mode", choices=("context", "noveltime", "all"), default="noveltime")
    parser.add_argument("--render-stride", type=positive, default=1, help="Source-frame gap of the global render grid")
    parser.add_argument("--render-batch-size", type=positive, default=1, help="Render frames per camera at once")
    parser.add_argument("--save-video", action="store_true", help="Write one MP4 per camera")
    parser.add_argument("--video-fps", type=float, default=30.0, help="Playback FPS; independent of source-frame stride")
    parser.add_argument("--no-png", action="store_true", help="Video output only (requires --save-video)")
    args = parse_arguments(parser, argv)
    if not args.list_scenes and (not args.scene or len(args.scene) != 1):
        parser.error("Inference requires exactly one --scene; use --list-scenes to find its id")
    if args.frames_per_chunk < 2:
        parser.error("--frames-per-chunk must be at least 2 (chunks share their boundary frame)")
    if args.max_chunks < 0:
        parser.error("--max-chunks must be nonnegative")
    if not 0 < args.video_fps < float("inf"):
        parser.error("--video-fps must be finite and positive")
    if args.no_png and not args.save_video:
        parser.error("--no-png requires --save-video")
    return args


def main(argv=None):
    args = parse(argv)
    import torch
    from omegaconf import OmegaConf
    from ff4dgs.inference.stream import (ConsistencyMemory, MergedScene, SceneSequence, anchor_camera_condition,
                                       uses_fixed_anchor_pose)

    seed_all(args.seed)
    raw, cfg = load_configuration(args, test_stage=True)
    dataset, _ = create_dataset(cfg, args.split, args.seed)
    try:
        candidates = select_scenes(dataset, args.scene, args.num_cameras)
        if args.list_scenes:
            for scene, _ in candidates:
                print(scene)
            return
        scene_id = candidates[0][0]
        sequence = SceneSequence(dataset, scene_id, args)
        model, checkpoint = build_model(cfg, args.checkpoint)
        args.output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(raw, args.output / "config.yaml")
        fixed = uses_fixed_anchor_pose(model)
        # fixed_anchor_pose: the anchor's own mean rig is every chunk's camera; no conditions.
        modes = ["fixed"] if fixed else ["free", "cond"] if args.mode == "both" else [args.mode]
        report = {"camera_policy": "fixed_anchor_pose" if fixed else "per-chunk first frame","checkpoint": checkpoint, "scene": scene_id, "modes": modes, "config_source": config_source(args),
                  "protocol": "Shared-boundary chunks; the first is the fixed anchor, later chunks read anchor + "
                              "previous (geometry and FineSplat KV); motion is per chunk. All chunks' Gaussians "
                              "are merged and rendered at every time with student cameras.",
                  "pose_bootstrap": args.pose_bootstrap, "camera_ids": sequence.cameras,
                  "sequence_start_frame": sequence.origin, "timestamp_scale_frames": sequence.scale,
                  "input_stride": sequence.stride, "frames_per_chunk": args.frames_per_chunk,
                  "start_chunk": sequence.start_chunk, "seed": sequence.seed, "requested_chunks": sequence.num_chunks,
                  "render_mode": args.render_mode, "render_stride": args.render_stride,
                  "video_fps": args.video_fps if args.save_video else None,
                  "chunks_completed": {mode: 0 for mode in modes}, "total_gaussians": {},
                  "rendered_frames_per_camera": {}, "complete": False}
        write_json(args.output / "run.json", report)
        device = next(model.encoder.parameters()).device
        with torch.no_grad():
            for mode in modes:
                memory, scene, anchor = ConsistencyMemory(), MergedScene(), None
                folder = args.output / mode
                model.encoder.to(device)
                for batch_cpu, info in sequence:
                    batch = to_device(batch_cpu)
                    per_camera = batch["context"]["image"].shape[1] // args.num_cameras
                    if mode == "cond" and anchor is None:
                        anchor = anchor_camera_condition(model, batch, args.pose_bootstrap)
                        folder.mkdir(parents=True, exist_ok=True)
                        torch.save({**to_device(anchor, "cpu"), "pose_bootstrap": args.pose_bootstrap},
                                   folder / "anchor_camera_condition.pt")
                    condition = None if anchor is None else tuple(
                        anchor[key].repeat_interleave(per_camera, dim=1) for key in ("extrinsic_c2w", "intrinsic"))
                    before = memory.snapshot()
                    encoded = memory.encode(model, batch, condition)
                    scene.append(encoded, batch, render_end=info["sample_end_frame"])
                    chunk_folder = folder / "chunks" / f"{info['chunk']:06d}"
                    chunk_folder.mkdir(parents=True, exist_ok=True)
                    if not args.no_png:
                        with SequenceWriter(chunk_folder / "context_gt", args.num_cameras) as writer:
                            writer.append(batch["context"]["image"])
                    torch.save({"camera_pose": to_device(encoded.camera_pose, "cpu"),
                                "depth": to_device(encoded.depth, "cpu"),
                                "context_timestamp": batch["context"]["timestamp"].cpu(),
                                "context_frame_offsets": batch["context"]["temporal_frame"].cpu()},
                               chunk_folder / "predictions.pt")
                    if args.save_gaussians:
                        torch.save({f.name: to_device(getattr(encoded.gaussians, f.name), "cpu")
                                    for f in fields(encoded.gaussians)}, chunk_folder / "gaussians.pt")
                    write_json(chunk_folder / "chunk.json", {
                        **info, "memory_before": before, "memory_after": memory.snapshot(),
                        "num_gaussians": scene.counts[-1],
                        "intra_gs_selection": encoded.intra_gs_selection_stats})
                    report["chunks_completed"][mode] += 1
                    write_json(args.output / "run.json", report)
                    print(f"{mode} source chunk {info['source_chunk']}; processed {info['chunk'] + 1}/{sequence.num_chunks}; "
                          f"stored {scene.counts[-1]} Gaussians", flush=True)
                    del encoded, batch
                del memory
                # Encoding is finished: keep every chunk's Gaussians, move the encoder out of the renderer's way.
                model.encoder.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                scene.merge(device)
                frames = scene.render_frames(args.render_mode, args.render_stride)
                write_json(folder / "render_timeline.json", {
                    "frame_offsets": frames.tolist(), "timestamps": (frames.float() / scene.scale).tolist(),
                    "gaussians_per_chunk": scene.counts, "total_gaussians": sum(scene.counts)})
                report["total_gaussians"][mode] = sum(scene.counts)
                write_json(args.output / "run.json", report)
                print(f"{mode}: merged {len(scene.counts)} chunks, {sum(scene.counts)} Gaussians; "
                      f"rendering {len(frames)} frames/camera", flush=True)
                with SequenceWriter(folder / args.render_mode, args.num_cameras,
                                    video=args.save_video, fps=args.video_fps, png=not args.no_png) as writer:
                    for color in scene.render(model.decoder.forward, mode=args.render_mode, stride=args.render_stride,
                                              frames_per_batch=args.render_batch_size):
                        writer.append(color)
                        if writer.counts[0] % 60 == 0:
                            print(f"{mode} render {writer.counts[0]}/{len(frames)} frames/camera", flush=True)
                report["rendered_frames_per_camera"][mode] = writer.counts[0]
                del scene
        report["complete"] = True
        write_json(args.output / "run.json", report)
    finally:
        close_dataset(dataset)


if __name__ == "__main__":
    main()
