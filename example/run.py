"""Replay FF4DGS Ours evaluation on preprocessed lossless MP4 scenes."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

EXAMPLE = Path(__file__).resolve().parent
PACKAGE = EXAMPLE.parent
CODE = EXAMPLE / "code"
DEFAULT_SCENES = {"n3dv": "cut_roasted_beef", "exorecon": "iiith_cooking_123_2"}
CHECKPOINT = "20261117_044818_ddp4_seed2_from10k_nosh_5k_step1500.ckpt"


def configure_environment():
    os.environ.update(
        FF4DGS_ROOT=str(CODE),
        FF4DGS_CKPT_DIR=str(PACKAGE / "assets/checkpoints"),
        TORCH_HOME=str(PACKAGE / "assets/checkpoints/torch"),
        HF_HUB_OFFLINE="1",
    )
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))
    os.chdir(CODE)


def run_n3dv(folder, shared_args, snapshot_frame):
    from ff4dgs.inference import n3dv
    from example_frames import N3DVScene

    example = N3DVScene(folder)
    try:
        n3dv.main(
            shared_args + [
                "--scene-root", str(folder),
                "--input-cameras", *map(str, example.input_cameras),
                "--target-camera", str(example.target_camera),
                "--last-input-frame", str(example.last_input_frame),
                "--metric-end", str(example.last_input_frame),
                "--camera-id-mapping", "filename", "--preprocess", "center-crop",
                "--full-metrics", "--lpips-alex", "--epa", "--no-png",
            ],
            open_scene=example.open,
            snapshot_frame=snapshot_frame,
        )
    finally:
        example.close()


def run_exorecon(folder, shared_args, snapshot_frame):
    from scripts.evaluation import render_val_videos
    from example_frames import ExoReconScene, already_preprocessed

    example = ExoReconScene(folder)
    try:
        render_val_videos.main(
            shared_args + [
                "--split-file", str(folder.parent / "sequences_val.txt"), "--scene", folder.name,
                "--frames", str(example.frame_count), "--metrics-end", str(example.frame_count - 1),
            ],
            dataset_factory=example.open,
            crop_views=already_preprocessed,
            snapshot_frame=snapshot_frame,
        )
    finally:
        example.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DEFAULT_SCENES)
    parser.add_argument("--scene", help="Scene name or 'all' (default: the cooking example).")
    parser.add_argument("--output", type=Path, help="New output directory (default: example/outputs).")
    parser.add_argument("--no-video", action="store_true", help="Save metrics and camera files only.")
    parser.add_argument("--export-ply", metavar="FRAME", type=int,
                        help="Export a static 3DGS PLY and comparison at one frame instead of evaluating.")
    parser.add_argument("--memory-fraction", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    if args.export_ply is not None and not 0 <= args.export_ply <= 294:
        parser.error("--export-ply must be a frame from 0 to 294")

    candidates = {
        manifest.parent.name: manifest.parent
        for manifest in sorted((EXAMPLE / args.dataset).glob("*/video_manifest.json"))
    }
    requested = args.scene or DEFAULT_SCENES[args.dataset]
    if requested == "all":
        scenes = list(candidates.values())
    elif requested in candidates:
        scenes = [candidates[requested]]
    else:
        parser.error(f"Unknown scene {requested!r}. Available scenes: {', '.join(candidates)}")
    if not scenes:
        parser.error(f"No example videos found for {args.dataset}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output.resolve() if args.output else EXAMPLE / "outputs" / f"{args.dataset}-{stamp}"
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    checkpoint = PACKAGE / "assets/trained" / CHECKPOINT
    if not checkpoint.is_file():
        parser.error(f"Missing checkpoint: {checkpoint}")
    configure_environment()

    run = run_n3dv if args.dataset == "n3dv" else run_exorecon
    for folder in scenes:
        config = folder / "config.yaml"
        if not config.is_file():
            config = EXAMPLE / "config.yaml"
        if not config.is_file():
            parser.error(f"Missing example configuration: {config}")
        destination = output / folder.name if requested == "all" else output
        shared = [
            "--output", str(destination), "--checkpoint", str(checkpoint),
            "--config-file", str(config), "--height", "448", "--width", "448",
            "--frames-per-chunk", "4", "--input-stride", "2",
            "--memory-fraction", str(args.memory_fraction), "--eager",
        ]
        if args.no_video or args.export_ply is not None:
            shared.append("--no-video")
        run(folder, shared, args.export_ply)
    label = "PLY export" if args.export_ply is not None else "Evaluation"
    print(f"{label} results saved to {output}")


if __name__ == "__main__":
    main()
