"""Validation visualization utilities."""

from typing import Any
import torch
from ff4dgs.utils.image import inverse_normalize, vis_depth_map
from ff4dgs.geometry.camera import get_normal_map
from ff4dgs.training.logger.visualization.annotation import add_label
from ff4dgs.training.logger.visualization.layout import hcat, vcat
from ff4dgs.training.logger.visualization.color_map import apply_color_map_to_image


class Visualizer:
    """Handles creation of validation comparison images."""

    @staticmethod
    def create_comparison_panels(
        batch: Any,
        output: Any,
        depth_dict: dict,
        distill_infos: Any,
        visualization_cache: dict | None = None,
        key: str = "target",
        frames_per_camera: int = 3,
        detailed: bool = True,
        include_rgb: bool = True,
    ) -> dict[str, tuple[list[torch.Tensor], list[str]]]:
        """Create separate galleries, with one compact comparison per view."""
        indices = Visualizer._select_views(batch, key, frames_per_camera)
        captions = [Visualizer._view_caption(batch, key, i) for i in indices]
        panels = {}
        if include_rgb:
            panels["rgb"] = Visualizer.create_rgb_panel(batch, output, key, frames_per_camera)

        rendered = output.depth.flatten(0, 1)[indices].float()
        head = depth_dict["depth"].squeeze(-1).flatten(0, 1)[indices].float()
        depths = [("Rendered depth", rendered), ("Head depth", head)]
        if distill_infos is not None and distill_infos.get("depth_map") is not None:
            teacher = distill_infos["depth_map"]
            if teacher.ndim == 5:
                teacher = teacher.squeeze(-1)
            depths.append(("Teacher depth (pseudo GT)", teacher.flatten(0, 1)[indices].float()))

        # The same color means the same depth in every column of this gallery.
        values = torch.cat([depth.reshape(-1) for _, depth in depths])
        values = values[torch.isfinite(values) & (values > 0)]
        if values.numel():
            near, far = torch.quantile(values, values.new_tensor([0.01, 0.99])).unbind()
            near = near.clamp_min(1e-6)
            far = torch.maximum(far, near * 1.001)
        else:
            near, far = rendered.new_tensor(1e-4), rendered.new_tensor(1.0)
        colored = [
            (label, vis_depth_map(depth.nan_to_num(nan=0.0).clamp_min(1e-6), near=near, far=far))
            for label, depth in depths
        ]
        depth_images = [
            Visualizer._panel([(label, images[j]) for label, images in colored])
            for j in range(len(indices))
        ]
        panels["depth"] = (
            depth_images,
            [
                f"{caption} | depth range={near.item():.4g}..{far.item():.4g}"
                for caption in captions
            ],
        )

        if not detailed:
            return panels

        intrinsics = batch[key]["intrinsics"].flatten(0, 1)[indices].float()
        normals = [
            (
                label.replace("depth", "normal"),
                (get_normal_map(depth, intrinsics).permute(0, 3, 1, 2) + 1) / 2,
            )
            for label, depth in depths[:2]
        ]
        panels["normal"] = (
            [
                Visualizer._panel([(label, images[j]) for label, images in normals])
                for j in range(len(indices))
            ],
            captions,
        )
        error = apply_color_map_to_image(
            (rendered - head).abs().nan_to_num(nan=1.0).clamp(0, 1), "magma"
        )
        panels["depth_error"] = (
            [Visualizer._panel([("|Rendered - Head| (0..1)", image)]) for image in error],
            captions,
        )

        # Flow buffers use black placeholders for views with no supervised pair.
        # Select real pairs separately, so a sampled RGB frame cannot hide all flow.
        for direction in ("fwd", "bwd"):
            cache = visualization_cache or {}
            gt = cache.get(f"optical_flow_gt_vis_{direction}")
            pred = cache.get(f"optical_flow_pred_vis_{direction}")
            if gt is None or pred is None:
                continue
            valid = ((gt != 0).flatten(1).any(1) | (pred != 0).flatten(1).any(1)).tolist()
            flow_indices = Visualizer._select_views(batch, key, frames_per_camera, valid=valid)
            if flow_indices:
                panels[f"flow_{direction}"] = (
                    [
                        Visualizer._panel(
                            [("RAFT flow (pseudo GT)", gt[i]), ("Predicted flow", pred[i])]
                        )
                        for i in flow_indices
                    ],
                    [Visualizer._view_caption(batch, key, i) for i in flow_indices],
                )
        return panels

    @staticmethod
    def create_rgb_panel(
        batch: Any, output: Any, key: str, frames_per_camera: int = 3
    ) -> tuple[list[torch.Tensor], list[str]]:
        indices = Visualizer._select_views(batch, key, frames_per_camera)
        gt = batch[key]["image"].flatten(0, 1)[indices].float()
        pred = output.color.flatten(0, 1)[indices].float()
        error = apply_color_map_to_image((gt - pred).abs().mean(1) / 0.25, "magma")
        return (
            [
                Visualizer._panel([("RGB GT", g), ("Rendered RGB", p), ("RGB MAE (0..0.25)", e)])
                for g, p, e in zip(gt, pred, error)
            ],
            [Visualizer._view_caption(batch, key, i) for i in indices],
        )

    @staticmethod
    def _select_views(
        batch: Any, key: str, frames_per_camera: int, valid: list[bool] | None = None
    ) -> list[int]:
        if frames_per_camera < 1:
            raise ValueError("media_frames_per_camera must be positive")
        b, v = batch[key]["image"].shape[:2]
        cameras = int(batch.get("num_cameras", [1])[0])
        per_camera = v // cameras
        indices = []
        for sample in range(b):
            for camera in range(cameras):
                candidates = [
                    sample * v + camera * per_camera + frame for frame in range(per_camera)
                ]
                if valid is not None:
                    candidates = [i for i in candidates if i < len(valid) and valid[i]]
                if candidates:
                    positions = (
                        torch.linspace(
                            0, len(candidates) - 1, min(frames_per_camera, len(candidates))
                        )
                        .long()
                        .tolist()
                    )
                    indices.extend(candidates[p] for p in positions)
        return indices

    @staticmethod
    def _view_caption(batch: Any, key: str, index: int) -> str:
        v = batch[key]["image"].shape[1]
        sample, view = divmod(index, v)
        cameras = int(batch.get("num_cameras", [1])[0])
        camera, frame = divmod(view, v // cameras)
        caption = f"{batch['scene'][sample]} | {key} | camera_index={camera} frame={frame}"
        timestamps = batch[key].get("timestamp")
        if timestamps is not None:
            caption += f" t={timestamps[sample, view].item():.4f}"
        return caption

    @staticmethod
    def _panel(items: list[tuple[str, torch.Tensor]]) -> torch.Tensor:
        panel = hcat(*(add_label(image.float(), label) for label, image in items))
        if max(panel.shape[-2:]) > 1024:
            panel = torch.nn.functional.interpolate(
                panel[None],
                scale_factor=1024 / max(panel.shape[-2:]),
                mode="bilinear",
                align_corners=False,
            )[0]
        return panel.clamp(0, 1)

    @staticmethod
    def create_test_comparison_image(
        batch: Any,
        rgb_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Create comparison image for test output.

        Args:
            batch: Batched example with context images.
            rgb_pred: Predicted RGB images.

        Returns:
            comparison: Combined comparison image tensor.
        """
        context_img = inverse_normalize(batch["context"]["image"][0])
        rgb_gt = batch["target"]["image"][0]

        comparison = hcat(
            add_label(vcat(*context_img), "Context"),
            add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
            add_label(vcat(*rgb_pred), "Target (Prediction)"),
        )

        return comparison
