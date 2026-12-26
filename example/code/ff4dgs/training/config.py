from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class N3DVVideoCfg:
    """Periodic N3DV held-out-camera evaluation of the saved checkpoint (ff4dgs/training/n3dv_video.py).

    Runs `python -m ff4dgs.inference.n3dv` as a subprocess on the training GPU after a checkpoint is
    saved; training waits for it. Failures and timeouts only print a warning."""
    enabled: bool = False
    every_n_train_steps: int = 3000      # multiple of checkpointing.every_n_train_steps
    keep_media_last: int = 3             # videos/PNGs of the newest evaluations; metrics.json of all are kept
    scene_root: Path = Path("/path/to/N3DV/cook_spinach")
    input_cameras: list[int] = field(default_factory=lambda: [5, 10, 15, 20])
    target_camera: int = 0
    height: int = 336
    width: int = 448
    frames_per_chunk: int = 5
    input_stride: int = 2
    render_parity: str = "even"          # all | even | odd source frames rendered
    max_chunks: int = 0                  # 0: all chunks
    memory_fraction: float = 0.1         # torch.cuda.set_per_process_memory_fraction in the subprocess
    timeout_seconds: int = 1800
    epa: bool = False
    own_chunk: bool = False


@dataclass
class FlowMonitorCfg:
    """Monitoring only (ff4dgs/training/logger/flow_monitor.py): on media steps, rank 0 runs SEA-RAFT
    on up to `max_pairs` consecutive context pairs of chunk N (different cameras first) and logs
    RAFT vs motion-head flow (`media_*/flow_compare`) and `monitor/*flow_epe*`. Not a loss; the
    RAFT network is not part of the module or its checkpoints. Failures only print a warning."""
    enabled: bool = False
    max_pairs: int = 4
    flow_range_px: float = 20.0          # shared colour range of both flow panels (and EPE map)


@dataclass
class TrainCfg:
    """Training-specific options and weights.

    Contains visualization flags, distillation/pose weights and other
    hyper-parameters referenced by the training loop.
    """
    output_path: Path
    print_log_every_n_steps: int
    # Permit TF32 for FP32 matmuls; bf16 autocast and parameter storage are unchanged.
    allow_tf32: bool = False
    warmup_steps_regularization: int = 0
    # Fraction of training steps whose backbone camera encoder is conditioned on the teacher's
    # poses (each camera's first frame); the rest are pose-free. Outputs are always predicted, and
    # the teacher itself is always conditioned on the dataset cameras.
    pose_condition_prob: float = 1.0
    # Time chunks per context window (each camera's frames split in order, boundary frame shared).
    # Every view is rendered only with its own chunk's Gaussians at its own chunk's camera; chunks
    # interact only through the anchor/previous KV caches (geometry and appearance tower).
    num_chunks: int = 1
    # GS selection: intra-chunk leave-one-time-out stage, then the
    # chronological temporal bank (ff4dgs/model/temporal_bank_select.py). Off by default.
    temporal_bank_gs_select: bool = False
    intra_gs_select_threshold: float = 0.10
    # With GS selection: also render every dense candidate (cumulative over chunks with the
    # temporal bank) and add dense_render_weight x (mse + lpips + ssim) of that render.
    dense_render_weight: float = 0.0
    dense_render_cumulative: bool = True
    intra_gs_select_alpha_threshold: float = 0.0  # also keep where accumulated alpha < this (0: off)
    # also keep where alpha > 0.5 and |1/d_render - 1/d_DA3| / median(1/d_DA3) > this (0: off)
    intra_gs_select_depth_threshold: float = 0.0
    intra_gs_select_structure_window: int = 7  # odd local SSIM window
    intra_gs_select_structure_threshold: float = 0.0  # local DSSIM > threshold adds GS even at small RGB error
    # bank stage: end (t_end) history GS misaligned at a later context time (RGB and inverse-depth wrong,
    # clearly in front of DA3), re-render, then append; needs intra_gs_select_depth_threshold > 0
    temporal_bank_truncate: bool = False
    # bank stage: also append still-missed candidates that the intra stage dropped (re-render after the appends)
    temporal_bank_fill_unallowed: bool = False
    # bank stage (evaluation): cut the forward lifespan of past GS whose removal would lower the time-t
    # input-view error by more than temporal_bank_shorten_threshold pixels (renderer gradient); split lifespans
    temporal_bank_shorten: bool = False
    temporal_bank_shorten_threshold: float = 1.0
    temporal_bank_shorten_marginal: float = 0.1   # temporal weight left at t after the cut
    temporal_bank_shorten_intra: bool = False     # also cut GS appended earlier in the same chunk
    # evaluation only (ignored while gradients are enabled): remove candidates with opacity below this
    # before GS selection (0: off)
    gs_select_min_opacity: float = 0.0
    # bank stage: at a chunk's first (shared boundary) frame, append any missed candidate, not only intra-kept ones
    temporal_bank_free_first_frame: bool = False
    intra_gs_select_warmup: int = 4000
    intra_gs_select_recovery: str = "all"  # endpoint-interleaved sweep over all times
    # Keep media galleries bounded; metrics still use every view and val batch.
    media_frames_per_camera: int = 3
    media_max_val_batches: int = 4
    media_every_n_steps: int = 500
    media_detail_every_n_steps: int = 5000
    media_context_tile_size: int = 112
    media_target_video: bool = True
    freeze_module_regex: list[str] = field(default_factory=list)
    # Per-module gradient clipping (opt-in). Empty: Lightning's global trainer.gradient_clip_val is
    # used as before. Otherwise it must give a max norm for each of the four groups
    # backbone | appearance | motion | other (see model_wrapper.grad_clip_group); each group is
    # clipped by its own norm and trainer.gradient_clip_val is ignored.
    module_grad_clip: dict[str, float] = field(default_factory=dict)
    n3dv_video: N3DVVideoCfg = field(default_factory=N3DVVideoCfg)
    flow_monitor: FlowMonitorCfg = field(default_factory=FlowMonitorCfg)


__all__ = ["FlowMonitorCfg", "N3DVVideoCfg", "TrainCfg"]
