"""Streaming pieces: lazy scene chunks, anchor + previous KV memory, and the merged Gaussian scene.

Chunks share their boundary frame (chunk N+1 starts at chunk N's last frame), as in training.
Times are global: temporal_frame is the source-frame offset from the sequence start and
timestamp = temporal_frame / timestamp_scale_frames.
"""
from bisect import bisect_right
from dataclasses import fields
import math

import torch

from ff4dgs.geometry.camera import static_reference_poses
from ff4dgs.inference.runtime import scene_seed, seed_all
from ff4dgs.model.backbone.kv_cache import KVCache
from ff4dgs.model.heads.appearance.appearance_tower import AppearanceKVCache
from ff4dgs.utils.chunks import cat_gaussians


def map_gaussians(gaussians, fn):
    return type(gaussians)(**{f.name: None if getattr(gaussians, f.name) is None else fn(getattr(gaussians, f.name))
                              for f in fields(gaussians)})


class SceneSequence:
    """Yields (batch, info) per chunk in source-frame order; images are decoded one chunk at a time."""

    def __init__(self, dataset, scene, args):
        if args.frames_per_chunk < 2:
            raise ValueError("Shared-boundary chunks need at least 2 frames per chunk")
        self.dataset, self.scene, self.args = dataset, scene, args
        self.seed = scene_seed(args.seed, scene)
        seed_all(self.seed)  # camera selection
        self.frames, self.cameras = dataset.get_frames_for_sampler(scene, args.num_cameras)
        if len(self.cameras) != args.num_cameras:
            raise ValueError("Scene does not contain the requested number of cameras")
        self.origin = int(self.frames[0]["num_frame"])
        self.scale = dataset.view_sampler.cfg.require_timestamp_scale_frames()
        self.stride = args.input_stride
        self.input_indices = range(0, len(self.frames), self.stride)
        self.chunk_step = args.frames_per_chunk - 1
        # Every chunk needs a frame beyond its shared first frame, hence inputs - 1.
        total = max(1, math.ceil((len(self.input_indices) - 1) / self.chunk_step))
        self.start_chunk = args.start_chunk
        if not 1 <= self.start_chunk <= total:
            raise ValueError(f"start_chunk must be within 1..{total}, got {self.start_chunk}")
        remaining = total - self.start_chunk + 1
        self.num_chunks = min(remaining, args.max_chunks) if args.max_chunks else remaining

    def __iter__(self):
        from ff4dgs.data.data_module import collate_fn
        from ff4dgs.data.transforms.crop import apply_crop_shim_to_views

        for index in range(self.num_chunks):
            source_chunk = self.start_chunk - 1 + index
            first = source_chunk * self.chunk_step
            indices = list(self.input_indices[first:first + self.args.frames_per_chunk])
            frames = self.dataset.get_frames_at_timesteps(self.scene, torch.tensor(indices), self.cameras)
            data = self.dataset.load_frames(frames, self.scene)
            offsets = torch.tensor([int(frame["num_frame"]) - self.origin for frame in frames], dtype=torch.float32)
            context = apply_crop_shim_to_views(
                {"image": data["images"], "extrinsics": data["extrinsics"], "intrinsics": data["intrinsics"]},
                (self.args.height, self.args.width))
            context.update(temporal_frame=offsets, timestamp=offsets / self.scale)
            example = {"context": context, "scene": self.scene, "camera_ids": self.cameras,
                       "num_cameras": len(self.cameras), "timestamp_scale_frames": self.scale}
            context_offsets = offsets[:len(indices)].long().tolist()
            # The non-context source frames after the last input belong to this sampling block:
            # stride 2, five contexts -> inputs 0..8, novel targets through 9.
            end = self.frames[min(indices[-1] + self.stride - 1, len(self.frames) - 1)]
            info = {"chunk": index, "source_chunk": source_chunk + 1, "context_frame_offsets": context_offsets,
                    "sample_end_frame": int(end["num_frame"]) - self.origin}
            yield collate_fn([example]), info


@torch.no_grad()
def anchor_camera_condition(model, batch, bootstrap="first-time"):
    """Fixed per-camera poses from the model's own DA3 on the anchor chunk (its first time or all of it)."""
    context = batch["context"]
    cameras = int(batch["num_cameras"][0])
    per_camera = context["image"].shape[1] // cameras
    selected = slice(None, None, per_camera) if bootstrap == "first-time" else slice(None)
    predicted = model.encoder.predict_cameras(
        context["image"][:, selected], num_cameras=cameras,
        temporal_frame=context["temporal_frame"][:, selected], timestamps=context["timestamp"][:, selected])
    poses, intrinsics = static_reference_poses(predicted["extrinsic_c2w"], predicted["intrinsic"], cameras)
    step = poses.shape[1] // cameras
    return {"extrinsic_c2w": poses[:, ::step].clone(), "intrinsic": intrinsics[:, ::step].clone(),
            "source_frame_offsets": context["temporal_frame"][:, selected].clone()}


def uses_fixed_anchor_pose(model) -> bool:
    """True when the model's cameras are the anchor chunk's mean rig (model.encoder.fixed_anchor_pose)."""
    return bool(getattr(getattr(getattr(model, "encoder", None), "cfg", None), "fixed_anchor_pose", False))


class ConsistencyMemory:
    """Caller-owned geometry + FineSplat KV memory, with optional fixed anchor."""

    def __init__(self, policy="anchor_previous"):
        self.temporal_bank = None  # train.temporal_bank_gs_select (detached, expired GS pruned)
        self.policy = policy
        self.geometry = KVCache(policy=policy)
        self.appearance = AppearanceKVCache(policy=policy)
        self.num_chunks = 0
        self.last_frame = None
        self.anchor_camera = None  # fixed_anchor_pose: the first chunk's per-camera rig

    def retained_chunks(self):
        if not self.num_chunks or self.policy == "none":
            return []
        latest = self.num_chunks - 1
        if self.policy == "all":
            return list(range(self.num_chunks))
        if self.policy == "anchor":
            return [0]
        if self.policy == "previous":
            return [latest]
        return [0, latest] if latest else [0]

    def snapshot(self):
        """Host metadata only; attention tensors are never copied back for logging."""
        def info(cache):
            return {"tokens_per_block": {str(k): list(v) for k, v in cache.sizes.items()},
                    "bytes": sum(x.numel() * x.element_size() for kv in cache.kv.values() for x in kv)}
        return {"chunks_encoded": self.num_chunks, "policy": self.policy,
                "retained_chunks": self.retained_chunks(),
                "anchor_chunk": 0 if self.num_chunks and self.policy in ("anchor_previous", "anchor", "all") else None,
                "sliding_chunk": self.num_chunks - 1 if self.num_chunks and
                                 (self.policy == "previous" or
                                  (self.num_chunks > 1 and self.policy in ("anchor_previous", "all"))) else None,
                "geometry": info(self.geometry), "appearance": info(self.appearance)}

    @torch.no_grad()
    def encode(self, model, batch, camera_condition=None):
        context = batch["context"]
        cameras = int(batch["num_cameras"][0])
        frames = context["temporal_frame"].reshape(cameras, -1)
        if self.last_frame is not None and not torch.equal(frames[:, 0], self.last_frame):
            raise ValueError("Each chunk must start at the previous chunk's last frame")
        kwargs = {} if camera_condition is None else {
            "input_extrinsics": camera_condition[0], "input_intrinsics": camera_condition[1]}
        fixed = uses_fixed_anchor_pose(model)
        if fixed and camera_condition is not None:
            raise ValueError("fixed_anchor_pose models take no camera conditions")
        if fixed and self.anchor_camera is not None:
            per_camera = frames.shape[1]
            kwargs = {"fixed_extrinsics": self.anchor_camera["extrinsic_c2w"].repeat_interleave(per_camera, 1),
                      "fixed_intrinsics": self.anchor_camera["intrinsic"].repeat_interleave(per_camera, 1)}
        has_tower = model.encoder.cfg.gaussian_head.appearance_tower is not None
        output = model.encoder.encode_chunk(
            context["image"], timestamps=context["timestamp"], num_cameras=cameras,
            kv_cache=self.geometry, appearance_cache=self.appearance if has_tower else None,
            temporal_frame=context["temporal_frame"], **kwargs)
        if fixed and self.anchor_camera is None:
            # The first chunk ran unconditioned with per-camera mean cameras: reuse them for every chunk.
            step = frames.shape[1]
            self.anchor_camera = {key: output.camera_pose[key][:, ::step].clone()
                                  for key in ("extrinsic_c2w", "intrinsic")}
        self.last_frame = frames[:, -1].clone()
        self.num_chunks += 1
        if hasattr(model, "select_intra_gaussians"):
            output = model.select_intra_gaussians(
                output, context["image"], context["timestamp"], cameras, inter_memory=self)
        return output


class MergedScene:
    """Keeps every chunk's Gaussians on CPU while encoding, then renders them all as one scene."""

    def __init__(self):
        self.parts, self.counts, self.frames = [], [], []
        self.poses, self.intrinsics = [], []
        self.gaussians = self.render_end = None

    @torch.no_grad()
    def append(self, encoded, batch, render_end=None):
        context = batch["context"]
        cameras = int(batch["num_cameras"][0])
        source = context["temporal_frame"][0].reshape(cameras, -1)[0].long().cpu()
        self.num_cameras, self.image_shape = cameras, tuple(context["image"].shape[-2:])
        self.scale = float(batch["timestamp_scale_frames"][0])
        self.parts.append(map_gaussians(encoded.gaussians, lambda x: x.detach().cpu()))
        self.counts.append(encoded.gaussians.means.shape[1])
        # Each camera's static student camera of the chunk (first frame, or the anchor rig).
        per_camera = len(source)
        self.poses.append(encoded.camera_pose["extrinsic_c2w"][0, ::per_camera].detach().cpu())
        self.intrinsics.append(encoded.camera_pose["intrinsic"][0, ::per_camera].detach().cpu())
        self.frames.append(source.tolist())
        self.render_end = int(source[-1]) if render_end is None else int(render_end)

    @torch.no_grad()
    def merge(self, device):
        self.gaussians = map_gaussians(cat_gaussians(self.parts), lambda x: x.to(device))
        self.parts.clear()
        self.poses = torch.stack(self.poses).to(device)
        self.intrinsics = torch.stack(self.intrinsics).to(device)
        return self.gaussians

    @torch.no_grad()
    def apply_end_times(self, events):
        """Apply bank-stage updates by GS id, earliest/smallest wins: events are
        (field, gs_id [N], value [N]) with field t_end or cov_t_fwd (2-tuples mean t_end)."""
        from dataclasses import replace
        g = self.gaussians
        if g.gs_id is None:
            raise ValueError("Bank updates need gs_id on the stored Gaussians")
        own = g.gs_id[0].to(torch.float64)
        order = own.argsort()
        matched = 0
        updates = {}
        for event in events:
            field, ids, values = event if len(event) == 3 else ("t_end", *event)
            ids = ids.to(g.means.device, torch.float64)
            pos = torch.searchsorted(own[order], ids).clamp_max(own.numel() - 1)
            match = own[order][pos] == ids
            target = order[pos[match]]
            if field not in updates:
                base = getattr(g, field)
                updates[field] = (base.clone() if base is not None
                                  else torch.full_like(g.t, float("inf")))
            updates[field][0].scatter_reduce_(0, target, values.to(g.means.device, torch.float32)[match], reduce="amin")
            matched += int(match.sum())
        self.gaussians = replace(g, **updates)
        return matched

    def render_frames(self, mode, stride):
        """context: input frames; noveltime: the global stride grid without inputs; all: both."""
        context = torch.tensor([t for chunk in self.frames for t in chunk]).unique(sorted=True)
        if mode == "context":
            return context
        frames = torch.arange(int(context[0]), self.render_end + 1, stride)
        return (torch.cat((frames, context)).unique(sorted=True) if mode == "all"
                else frames[~torch.isin(frames, context)])

    def chunk_at_frame(self, frame):
        """View of the merged scene containing only the frame's chunk (later chunk at a shared boundary)."""
        from copy import copy
        from ff4dgs.utils.chunks import slice_gaussians
        k = bisect_right([frames[0] for frames in self.frames], frame) - 1
        if k < 0 or frame > self.frames[k][-1]:
            raise ValueError(f"frame {frame} outside encoded chunks")
        start = sum(self.counts[:k])
        scene = copy(self)
        scene.gaussians = slice_gaussians(self.gaussians, start, start + self.counts[k])
        return scene

    @torch.no_grad()
    def nonzero_opacity_gaussians(self, timestamp, decoder=None):
        """Drop only Gaussians whose effective opacity at this global time is exactly zero in fp32.

        No epsilon, time window or chunk selection: every nonzero contribution of every chunk stays.
        marginal_t maps the global time to each Gaussian's chunk-local time (t_origin/t_span)."""
        from ff4dgs.model.temporal_bank_select import active_mask
        indices = active_mask(self.gaussians, timestamp, decoder).nonzero().squeeze(-1)
        return map_gaussians(self.gaussians, lambda x: x.index_select(1, indices))

    @torch.no_grad()
    def render(self, decoder, *, mode, stride, frames_per_batch=1):
        """Yield camera-major [1, cameras * frames, 3, H, W] batches rendered from all merged Gaussians.

        The camera of each time is its chunk's first-frame prediction; a shared boundary frame
        uses the later chunk."""
        frames = self.render_frames(mode, stride)
        starts = [chunk[0] for chunk in self.frames]
        device = self.gaussians.means.device
        for start in range(0, len(frames), frames_per_batch):
            selected = frames[start:start + frames_per_batch]
            times = (selected.float() / self.scale).to(device)
            colors = [[] for _ in range(self.num_cameras)]
            for j, frame in enumerate(selected.tolist()):
                chunk = bisect_right(starts, frame) - 1
                active = self.nonzero_opacity_gaussians(times[j], decoder)
                for camera in range(self.num_cameras):
                    colors[camera].append(decoder(
                        gaussians=active, extrinsics=self.poses[chunk:chunk + 1, camera:camera + 1],
                        intrinsics=self.intrinsics[chunk:chunk + 1, camera:camera + 1],
                        image_shape=self.image_shape, ts=times[j:j + 1][None]).color)
                del active
            yield torch.cat([image for camera in colors for image in camera], dim=1)
