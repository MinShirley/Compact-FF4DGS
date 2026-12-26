"""Periodic N3DV held-out-camera evaluation of the checkpoint just saved during training.

After `StepCheckpoint` writes a checkpoint at a step that is a multiple of
`train.n3dv_video.every_n_train_steps`, rank 0 runs `python -m ff4dgs.inference.n3dv` in a
subprocess on its own training GPU (all ranks wait at a barrier). The subprocess bounds its
allocator with `torch.cuda.set_per_process_memory_fraction(memory_fraction)` and frees all of its
memory when it exits; the training process only empties its own allocator cache first.

Results: <run>/n3dv/step_XXXXXXXX/ (evaluation.json, render.log, render/{run,metrics}.json and
videos). metrics.json is kept for every evaluation; videos/PNGs only for the newest
`keep_media_last`. The PSNR summary is logged as n3dv/psnr_{all,context,noveltime}.

A failure or timeout prints a warning and training continues.

DDP: the ranks do not wait in the training process group (its collective timeout, 30 min by
default, would abort NCCL while rank 0 is still inside a long evaluation). They wait in a dedicated
gloo group created at the first evaluation, whose timeout is the subprocess timeout plus
BARRIER_MARGIN_SECONDS (setup, cleanup, report writing, pruning, logging). Single process: the
strategy's barrier (a no-op).
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from ff4dgs.training.config import N3DVVideoCfg

ROOT = Path(__file__).resolve().parents[2]
KIND = "gc4d_periodic_n3dv"
MEDIA_SUFFIXES = (".mp4", ".png")
BARRIER_MARGIN_SECONDS = 900  # beyond the subprocess timeout: everything rank 0 does around it
# metrics.json summary name -> W&B scalar
SCALARS = {"all": "n3dv/psnr_all", "novelview_context": "n3dv/psnr_context",
           "novelview_noveltime": "n3dv/psnr_noveltime"}


def gaussian_counts(run: dict) -> dict[str, float]:
    """Gaussians kept in the evaluated scene vs the per-pixel candidates (GS selection: fewer kept)."""
    total = run.get("total_gaussians")
    if total is None:
        return {}
    counts = {"total": total}
    stats = [s for chunk in run.get("intra_gs_selection") or [] for s in chunk]
    if stats:
        counts["candidates"] = sum(s["candidates"] for s in stats)
        counts["keep_ratio"] = total / counts["candidates"]
        if "intra_selected" in stats[0]:  # temporal bank: intra stage, then the bank stage
            intra = sum(s["intra_selected"] for s in stats)
            counts["intra_selected"] = intra
            counts["intra_keep_ratio"] = intra / counts["candidates"]
            counts["bank_keep_ratio"] = sum(s["selected"] for s in stats) / max(intra, 1)
            counts["bank_live"] = stats[-1]["bank_before"] + stats[-1]["selected"]  # unexpired bank at the end
    return counts


def validate(cfg: N3DVVideoCfg, checkpoint_every: int) -> None:
    if cfg.every_n_train_steps <= 0 or cfg.keep_media_last < 1:
        raise ValueError("train.n3dv_video: every_n_train_steps and keep_media_last must be positive")
    if checkpoint_every <= 0 or cfg.every_n_train_steps % checkpoint_every:
        raise ValueError(f"train.n3dv_video.every_n_train_steps={cfg.every_n_train_steps} must be a multiple "
                         f"of checkpointing.every_n_train_steps={checkpoint_every}")
    if cfg.timeout_seconds <= 0 or not 0 < cfg.memory_fraction <= 1:
        raise ValueError("train.n3dv_video: timeout_seconds > 0 and memory_fraction in (0, 1] required")
    if cfg.render_parity not in ("all", "even", "odd"):
        raise ValueError("train.n3dv_video.render_parity must be all, even or odd")
    if len(set(cfg.input_cameras)) != len(cfg.input_cameras) or cfg.target_camera in cfg.input_cameras:
        raise ValueError("train.n3dv_video: input cameras must be unique and exclude the target camera")


def barrier_timeout(cfg: N3DVVideoCfg) -> timedelta:
    """Timeout of the evaluation barriers: the whole rank-0 evaluation plus a margin."""
    return timedelta(seconds=cfg.timeout_seconds + BARRIER_MARGIN_SECONDS)


def require_coordination(world_size: int) -> None:
    """Start-up check: a multi-rank run needs the gloo backend for the evaluation barriers (an
    NCCL/default-group barrier would time out with the training process group)."""
    import torch.distributed as dist
    if world_size > 1 and not (dist.is_available() and dist.is_gloo_available()):
        raise RuntimeError("train.n3dv_video with DDP needs torch.distributed gloo for its barriers; "
                           "disable train.n3dv_video or use a single GPU")


class N3DVVideoEvaluation:
    def __init__(self, cfg: N3DVVideoCfg, run_dir: Path, checkpoint_every: int):
        validate(cfg, checkpoint_every)
        self.cfg = cfg
        self.run_dir = Path(run_dir).resolve()
        self.root = self.run_dir / "n3dv"
        self.last_step = -1
        self._group = None  # dedicated gloo group (DDP), created collectively at the first evaluation

    def _barrier(self, trainer, name: str) -> None:
        import torch.distributed as dist
        if int(getattr(trainer, "world_size", 1)) <= 1 or not (dist.is_available() and dist.is_initialized()):
            trainer.strategy.barrier(name)
            return
        if self._group is None:  # every rank reaches the same evaluation step, so this is collective
            self._group = dist.new_group(backend="gloo", timeout=barrier_timeout(self.cfg))
        dist.barrier(group=self._group)

    def should_run(self, step: int) -> bool:
        return (self.cfg.enabled and step > 0 and step % self.cfg.every_n_train_steps == 0
                and step != self.last_step)

    def after_checkpoint(self, trainer, checkpoint: Path) -> None:
        """Never raises from the evaluation itself; other ranks wait at two barriers (DDP: in the
        dedicated gloo group with barrier_timeout, not in the training process group)."""
        step = int(trainer.global_step)
        if not self.should_run(step):
            return
        self.last_step = step
        self._barrier(trainer, "n3dv_video_start")
        try:
            if trainer.is_global_zero:
                try:
                    summary = self._evaluate(trainer, Path(checkpoint), step)
                    if summary is not None:
                        self._log(trainer, step, summary)
                except Exception as exc:  # noqa: BLE001 - evaluation must never stop training
                    print(f"[N3DV step {step}] WARNING: evaluation failed: {exc!r}; training continues", flush=True)
        finally:
            self._barrier(trainer, "n3dv_video_end")

    def _environment(self, trainer) -> dict[str, str]:
        env = dict(os.environ)
        for key in list(env):  # the subprocess is a standalone single-GPU job, not a DDP rank
            if key in {"RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
                       "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"} or key.startswith("TORCHELASTIC_"):
                del env[key]
        device = trainer.strategy.root_device
        if device.type == "cuda":  # the training GPU of this rank (index or UUID)
            index = device.index or 0
            visible = env.get("CUDA_VISIBLE_DEVICES")
            env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index].strip() if visible else str(index)
        env.update({"PYTHONPATH": str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1", "PYTHONNOUSERSITE": "1"})
        return env

    def command(self, checkpoint: Path, output: Path) -> list[str]:
        cfg = self.cfg
        return [sys.executable, "-m", "ff4dgs.inference.n3dv",
                "--scene-root", str(cfg.scene_root), "--checkpoint", str(Path(checkpoint).resolve()),
                "--run-dir", str(self.run_dir), "--output", str(output),
                "--input-cameras", *map(str, cfg.input_cameras), "--target-camera", str(cfg.target_camera),
                "--height", str(cfg.height), "--width", str(cfg.width),
                "--frames-per-chunk", str(cfg.frames_per_chunk), "--input-stride", str(cfg.input_stride),
                "--render-parity", cfg.render_parity, "--no-png", "--eager",
                "--max-chunks", str(cfg.max_chunks), "--memory-fraction", str(cfg.memory_fraction)]

    def _run(self, command: list[str], env: dict[str, str], log) -> int:
        """subprocess.run kills the child on timeout (TimeoutExpired is raised afterwards)."""
        return subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                              timeout=self.cfg.timeout_seconds, check=False).returncode

    def _evaluate(self, trainer, checkpoint: Path, step: int) -> dict | None:
        """Return metrics.json's summary, or None (result already present or evaluation failed)."""
        folder = self.root / f"step_{step:08d}"
        if folder.exists():  # repeated callback or resumed run: never overwrite a result
            print(f"[N3DV step {step}] result already exists: {folder}", flush=True)
            return None
        folder.mkdir(parents=True)
        started = time.monotonic()
        command = self.command(checkpoint, folder / "render")
        report = {"kind": KIND, "step": step, "checkpoint": str(checkpoint.resolve()),
                  "settings": asdict(self.cfg), "command": command, "status": "running"}
        marker = folder / "evaluation.json"
        save = lambda: marker.write_text(json.dumps(report, default=str, indent=2) + "\n")
        save()
        summary = None
        try:
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            if not (self.run_dir / ".hydra/config.yaml").is_file():
                raise FileNotFoundError("N3DV evaluation needs the run's .hydra/config.yaml")
            if trainer.strategy.root_device.type == "cuda":
                import torch
                torch.cuda.empty_cache()  # give the cached training blocks back for the subprocess
            print(f"[N3DV step {step}] rendering ({self.cfg.render_parity} frames) -> {folder}", flush=True)
            with (folder / "render.log").open("w") as log:
                report["returncode"] = self._run(command, self._environment(trainer), log)
            if report["returncode"]:
                raise RuntimeError(f"renderer exited with {report['returncode']}; see {folder / 'render.log'}")
            if not json.loads((folder / "render/run.json").read_text()).get("complete"):
                raise RuntimeError("renderer did not finish")
            summary = json.loads((folder / "render/metrics.json").read_text())["summary"]
            report.update(status="complete", summary=summary)
            print(f"[N3DV step {step}] PSNR " + ", ".join(
                f"{k}={v['mean_psnr_db']} ({v['frames']} frames)" for k, v in summary.items()), flush=True)
            gaussians = gaussian_counts(json.loads((folder / "render/run.json").read_text()))
            if gaussians:
                print(f"[N3DV step {step}] Gaussians {gaussians}", flush=True)
                summary = {**summary, "gaussians": gaussians}
                report["summary"] = summary
        except Exception as exc:  # noqa: BLE001 - includes subprocess.TimeoutExpired
            report.update(status="failed", error=repr(exc))
            print(f"[N3DV step {step}] WARNING: failed: {exc!r}; training continues", flush=True)
        finally:
            report["seconds"] = time.monotonic() - started
            save()
            self.prune()
        return summary

    @staticmethod
    def scalars(summary: dict) -> dict[str, float]:
        result = {}
        for name, key in SCALARS.items():
            value = (summary.get(name) or {}).get("mean_psnr_db")
            if value is not None:
                result[key] = float(value)
                result[key.replace("psnr_", "frames_")] = float(summary[name]["frames"])
        for name, value in (summary.get("gaussians") or {}).items():
            result[f"n3dv/gs_{name}"] = float(value)
        return result

    def _log(self, trainer, step: int, summary: dict) -> None:
        metrics = self.scalars(summary)
        for logger in trainer.loggers:  # rank 0 only (called inside is_global_zero)
            try:
                logger.log_metrics(metrics, step=step)
            except Exception as exc:  # noqa: BLE001
                print(f"[N3DV step {step}] WARNING: logging failed: {exc!r}", flush=True)

    def prune(self) -> None:
        """Delete videos/PNGs of all but the newest keep_media_last evaluations (metrics stay)."""
        if not self.root.is_dir():
            return
        managed = []
        for folder in self.root.iterdir():
            if folder.is_symlink() or not folder.is_dir() or not re.fullmatch(r"step_\d+", folder.name):
                continue
            marker = folder / "evaluation.json"
            try:
                report = json.loads(marker.read_text())
            except (OSError, ValueError):
                continue
            step = int(folder.name.removeprefix("step_"))
            if report.get("kind") == KIND and report.get("step") == step:
                managed.append((step, folder))
        for _, folder in sorted(managed, reverse=True)[self.cfg.keep_media_last:]:
            for path in sorted(folder.rglob("*"), reverse=True):  # deepest first
                if path.is_symlink():
                    continue
                if path.is_file() and path.suffix in MEDIA_SUFFIXES:
                    path.unlink()
                elif path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
