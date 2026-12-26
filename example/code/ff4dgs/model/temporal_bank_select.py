"""Intra selection + chronological temporal bank (train.temporal_bank_gs_select).

Each chunk is first reduced by the independent intra selection (ff4dgs/model/intra_gs_select.py).
With no incoming bank the first chunk's intra result is the bank. Every later chunk visits its
context times t1, t2, ... in order: render the bank plus the GS already appended from this chunk at
the context cameras of that time, and append the intra-eligible GS of that time whose source pixel
has mean abs RGB error > threshold (or, with intra_gs_select_alpha_threshold > 0, accumulated
alpha below it). Appended GS are unmodified (time centre, cov_t, t_origin/t_span,
motion, opacity): the bank is a temporal 4DGS set, no static bypass, no lifetime change.

Only the masks are computed without gradients; the selected GS are gathered from the live encoder
tensors, so the reconstruction losses reach the current chunk and every earlier chunk of the bank.
Views of chunk k render the bank of chunks 0..k (`render_by_chunk(..., cumulative=True)`).
Reference implementation (inference only): outputs/analysis/20261120/n3dv_step15000_opacity/temporal_error_bank.py.
"""
from dataclasses import replace
import math

import torch

from ff4dgs.model.intra_gs_select import (compact_batch, needs_gaussian, select_chunk_masks, take_sample,
                                        validate_selection_config)
from ff4dgs.utils.chunks import cat_gaussians, chunk_view_indices, slice_gaussians


def active_mask(gs, timestamp, decoder=None):
    """GS of a one-sample set with nonzero effective opacity at `timestamp` (exact zeros only).
    With opacity SH the base opacity is not the rendered one, so only the temporal weight counts."""
    marginal = gs.marginal_t(timestamp.reshape(1, 1))
    if gs.opacity_sh is not None:   # view-dependent opacity: a zero base can still be visible
        if getattr(getattr(decoder, "cfg", None), "opacity_sh_mode", "logit") == "nopo4d":
            return ((gs.opacities * marginal)[0] != 0) | gs.opacity_sh[0].ne(0).any(dim=-1)
        return marginal[0] != 0
    return (gs.opacities * marginal)[0] != 0


@torch.no_grad()
def chronological_mask(dense, intra_mask, history, images, timestamps, camera_pose,
                       num_cameras, stride, decoder, threshold, alpha_threshold=0.0, ref_depth=None,
                       depth_threshold=0.0, counts=None, truncate=False, structure_threshold=0.0, structure_window=7,
                       fill_unallowed=False, free_first_frame=False, shorten=False, shorten_threshold=1.0,
                       shorten_marginal=0.1, shorten_intra=False):
    """One sample (batch 1, no padding). Returns the accepted candidate mask and per-time stats.
    The coverage render at time t always leaves out history GS that exist only at t (centre t, no
    forward half: with split lifespans, the previous chunk's last frame on the shared boundary
    frame); they are gone right after t, so counting them as coverage left the next chunk's first
    frame without its GS (fixed 2026-11-16). free_first_frame: at the chunk's first (shared boundary)
    frame any missed candidate may be appended, not only the intra-kept ones. shorten (evaluation):
    history GS that make the time-t render worse (see `harmful_history`) get their forward lifespan
    cut so they are not rendered from t on (their past stays); the history's cov_t_fwd is updated in
    place, then the appends are decided on the re-render. shorten_intra: also GS appended earlier in
    this chunk (`dense` is cut in place; the caller takes their cov_t_fwd from it). fill_unallowed: after the intra-allowed appends, re-render and also append any
    candidate of time t whose pixel is still missed (intra dropped it assuming other times of the
    chunk would cover it, but the bank did not append those).
    truncate: before deciding the appends of a time, end (t_end) the history GS that are misaligned
    there (see `misaligned_history`), re-render, then append where pixels are still missed; the
    history's t_end is updated in place."""
    _, views, _, height, width = images.shape
    if views % num_cameras:
        raise ValueError("Context views must be camera-major")
    times = views // num_cameras
    offset = stride // 2
    pixels = len(range(offset, height, stride)) * len(range(offset, width, stride))
    if dense.means.shape[1] != views * pixels or intra_mask.shape != (views * pixels,):
        raise ValueError("Temporal bank selection requires one candidate per sampled context pixel")
    clock = timestamps.reshape(1, num_cameras, times)
    if not torch.equal(clock, clock[:, :1].expand_as(clock)):
        raise ValueError("Temporal bank selection requires synchronized context cameras")
    allowed = intra_mask.reshape(num_cameras, times, pixels)
    accepted = torch.zeros_like(allowed)
    stats = []
    for k in range(times):
        views_at_time = torch.arange(num_cameras, device=images.device) * times + k
        ts = timestamps[:, views_at_time]
        def lasting():
            """History GS kept for the coverage render at t (drops those that exist only at t)."""
            keep = torch.ones(history.means.shape[1], dtype=torch.bool, device=history.means.device)
            if history.cov_t_fwd is not None:
                origin = history.t_origin if history.t_origin is not None else torch.zeros_like(history.t)
                span = history.t_span if history.t_span is not None else torch.ones_like(history.t)
                centre = (origin + span * history.t)[0]
                keep = ~((history.cov_t_fwd[0] <= 0) & ((centre - ts[0, 0]).abs() <= 1e-6 * span[0].abs().clamp_min(1)))
            return keep

        def coverage(current):
            """Render (bank at time t) used to decide the appends."""
            hist = None if history is None else take_sample(history, 0, lasting())
            bank = current if hist is None else cat_gaussians([hist, current])
            active = take_sample(bank, 0, active_mask(bank, ts[0, 0], decoder))
            return decoder(gaussians=active, extrinsics=camera_pose["extrinsic_c2w"][:, views_at_time],
                           intrinsics=camera_pose["intrinsic"][:, views_at_time],
                           image_shape=(height, width), ts=ts), bank, active

        current = take_sample(dense, 0, accepted.flatten())
        rendered, bank, active = coverage(current)
        truncated = 0
        if truncate and history is not None:
            chosen = misaligned_history(history, rendered, images[:, views_at_time], ref_depth[:, views_at_time],
                                        {k_: v[:, views_at_time] for k_, v in camera_pose.items()},
                                        ts[0, 0], threshold, depth_threshold)
            truncated = int(chosen.numel())
            if truncated:
                history.t_end[0, chosen] = ts[0, 0] - 1e-6        # gone from this time on
                rendered, bank, active = coverage(current)
        shortened = 0
        if shorten and history is not None:
            found = harmful_history(history, lasting(), current, images[:, views_at_time],
                                    {k_: v[:, views_at_time] for k_, v in camera_pose.items()},
                                    ts, decoder, (height, width), shorten_threshold,
                                    accepted.flatten().nonzero().squeeze(-1) if shorten_intra else None)
            chosen, chosen_cur = found if shorten_intra else (found, found[:0])
            shortened = int(chosen.numel()) + int(chosen_cur.numel())
            if chosen.numel():
                cut_forward_lifespan(history, chosen, ts[0, 0], shorten_marginal)
            if chosen_cur.numel():
                cut_forward_lifespan(dense, chosen_cur, ts[0, 0], shorten_marginal)
                current = take_sample(dense, 0, accepted.flatten())
            if shortened:
                rendered, bank, active = coverage(current)
        high = needs_gaussian(rendered, images[:, views_at_time], threshold, alpha_threshold,
                              None if ref_depth is None else ref_depth[:, views_at_time], depth_threshold, counts, structure_threshold, structure_window)
        high = high[0, :, offset::stride, offset::stride].reshape(num_cameras, pixels)
        gate = torch.ones_like(allowed[:, k]) if (free_first_frame and k == 0 and history is not None) else allowed[:, k]
        new = high & gate & ~accepted[:, k]
        accepted[:, k] |= new
        filled = 0
        if fill_unallowed and history is not None:
            rendered2, _, _ = coverage(take_sample(dense, 0, accepted.flatten()))
            still = needs_gaussian(rendered2, images[:, views_at_time], threshold, alpha_threshold,
                                   None if ref_depth is None else ref_depth[:, views_at_time], depth_threshold,
                                   None, structure_threshold, structure_window)
            still = still[0, :, offset::stride, offset::stride].reshape(num_cameras, pixels)
            extra = still & ~accepted[:, k]
            accepted[:, k] |= extra
            filled = int(extra.sum())
            new = new | extra
        stats.append(dict(time=k, bank_before=bank.means.shape[1], active=active.means.shape[1],
                          high_error=int(high.sum()), appended=int(new.sum()), truncated=truncated,
                          filled=filled, shortened=shortened))
    return accepted.flatten(), stats


def harmful_history(history, keep, current, images, camera_pose, ts, decoder, image_shape, threshold,
                    current_index=None):
    """GS whose removal would lower the time-t render error of the input views by more than
    `threshold` (pixel units of mean-channel absolute error), estimated to first order from the
    renderer: score_i = alpha_i * dE/dalpha_i, E = sum |render - image|. Only GS with time centre
    before t are candidates. Returns history indices; with `current_index` (dense index of each
    `current` GS) also the dense indices of harmful GS appended earlier in this chunk."""
    t = ts[0, 0]
    hidx = keep.nonzero().squeeze(-1)
    hist = take_sample(history, 0, keep)
    n_hist = hidx.numel()
    bank = cat_gaussians([hist, current])
    aidx = active_mask(bank, t, decoder).nonzero().squeeze(-1)
    empty = hidx[:0]
    if aidx.numel() == 0:
        return (empty, empty) if current_index is not None else empty
    gs = take_sample(bank, 0, aidx)
    with torch.enable_grad():
        opacity = gs.opacities.detach().clone().requires_grad_(True)
        out = decoder(gaussians=replace(gs, opacities=opacity), extrinsics=camera_pose["extrinsic_c2w"],
                      intrinsics=camera_pose["intrinsic"], image_shape=image_shape, ts=ts)
        error = (out.color.float() - images.float()).abs().mean(dim=2).sum()
        (grad,) = torch.autograd.grad(error, opacity)
    score = (grad * opacity.detach())[0]
    origin = bank.t_origin if bank.t_origin is not None else torch.zeros_like(bank.t)
    span = bank.t_span if bank.t_span is not None else torch.ones_like(bank.t)
    past = (origin + span * bank.t)[0, aidx] < t - 1e-9
    harmful = aidx[(score > threshold) & past]                     # indices into `bank`
    from_hist = hidx[harmful[harmful < n_hist]]
    if current_index is None:
        return from_hist
    return from_hist, current_index[harmful[harmful >= n_hist] - n_hist]


def cut_forward_lifespan(history, idx, t, marginal=1e-3):
    """Shorten the forward half-lifespan of history GS `idx` (one sample, in place) so that their
    temporal marginal at time t is `marginal` (faded at t, gone soon after); the backward half stays."""
    origin = history.t_origin if history.t_origin is not None else torch.zeros_like(history.t)
    span = history.t_span if history.t_span is not None else torch.ones_like(history.t)
    local = (t - origin[0, idx]) / span[0, idx]
    delta = (local - history.t[0, idx]).clamp_min(0)
    cov = delta.square() / (-2.0 * math.log(marginal))
    history.cov_t_fwd[0, idx] = torch.minimum(history.cov_t_fwd[0, idx], cov)


def misaligned_history(history, rendered, images, ref_depth, camera_pose, t, rgb_threshold, depth_threshold,
                       min_effective_opacity=0.01):
    """Indices of history GS (one sample) to end at time t: centre before t, visible at t, and whose
    centre moved to t projects (in any camera) into a pixel that is wrong in both RGB (> rgb_threshold)
    and inverse depth vs DA3 (> depth_threshold x median, where alpha > 0.5), lying clearly in front
    of the DA3 surface (a floater / stale layer occluding it). Their past stays untouched."""
    origin = history.t_origin if history.t_origin is not None else torch.zeros_like(history.t)
    span = history.t_span if history.t_span is not None else torch.ones_like(history.t)
    eff = history.opacities * history.marginal_t(t.reshape(1, 1))
    cand = ((origin + span * history.t)[0] < t) & (eff[0] >= min_effective_opacity)
    cand = cand.nonzero().squeeze(-1)
    if cand.numel() == 0:
        return cand
    rgb_err = (rendered.color.float() - images.float()).abs().mean(dim=2)[0]          # [C, H, W]
    inv_ref = 1.0 / ref_depth[0].float().clamp_min(1e-6)
    inv_ren = 1.0 / rendered.depth[0].float().clamp_min(1e-6)
    scale = inv_ref.flatten(1).median(dim=1).values                                     # [C]
    wrong = ((rgb_err > rgb_threshold) & ((inv_ren - inv_ref).abs() > depth_threshold * scale[:, None, None])
             & (rendered.alpha[0].float() > 0.5))
    sub = take_sample(history, 0, cand)
    moved = sub.transform_to_target_time(t.reshape(1), 0)["means"][0]                    # [N, 3]
    cams, h, w = wrong.shape
    hit = torch.zeros(cand.numel(), dtype=torch.bool, device=moved.device)
    for c in range(cams):
        w2c = torch.linalg.inv(camera_pose["extrinsic_c2w"][0, c].float())
        p = moved @ w2c[:3, :3].T + w2c[:3, 3]
        z = p[:, 2]
        K = camera_pose["intrinsic"][0, c].float().clone()
        if K[0, 0] < 10:                                       # normalised intrinsics
            K[0] = K[0] * w
            K[1] = K[1] * h
        u = (K[0, 0] * p[:, 0] / z.clamp_min(1e-6) + K[0, 2]).floor().long()
        v = (K[1, 1] * p[:, 1] / z.clamp_min(1e-6) + K[1, 2]).floor().long()
        ok = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = ok.nonzero().squeeze(-1)
        uu, vv = u[idx], v[idx]
        front = 1.0 / z[idx] > inv_ref[c, vv, uu] + depth_threshold * scale[c]
        hit[idx[wrong[c, vv, uu] & front]] = True
    return cand[hit]


def select_temporal_bank(output, *, images, timestamps, num_cameras, num_chunks, stride,
                         decoder, cfg, step, history=None, truncation_events=None):
    """Select every chunk of `output`; returns (output, bank). `history`: incoming bank (streaming).
    With train.temporal_bank_truncate the bank stage also ends misaligned history GS (t_end); the
    end times reach the earlier chunks of this window, the incoming bank and, by gs_id, the list
    `truncation_events` (streaming: applied to the stored chunks before rendering)."""
    validate_selection_config(cfg)
    if step is None and cfg.intra_gs_select_warmup > 0:
        raise ValueError("Selection warmup needs a checkpoint global_step; use warmup=0 for weights-only inference")
    if step is not None and step < cfg.intra_gs_select_warmup:
        return output, history
    if output.gaussians is None:
        return output, history
    if output.gaussians.valid_mask is not None:
        raise ValueError("Temporal bank selection must run on the dense candidates")
    threshold = cfg.intra_gs_select_threshold
    alpha_threshold = getattr(cfg, "intra_gs_select_alpha_threshold", 0.0)
    depth_threshold = getattr(cfg, "intra_gs_select_depth_threshold", 0.0)
    structure_window = getattr(cfg, "intra_gs_select_structure_window", 7)
    structure_threshold = getattr(cfg, "intra_gs_select_structure_threshold", 0.0)
    fill_unallowed = bool(getattr(cfg, "temporal_bank_fill_unallowed", False))
    free_first_frame = bool(getattr(cfg, "temporal_bank_free_first_frame", False))
    # evaluation only: training selects among all candidates (no pre-selection opacity filter)
    min_opacity = 0.0 if torch.is_grad_enabled() else float(getattr(cfg, "gs_select_min_opacity", 0.0))
    truncate = bool(getattr(cfg, "temporal_bank_truncate", False))
    # evaluation only: in training the cut would replace differentiable lifespans and skip their gradient
    shorten = bool(getattr(cfg, "temporal_bank_shorten", False)) and not torch.is_grad_enabled()
    shorten_intra = shorten and bool(getattr(cfg, "temporal_bank_shorten_intra", False))
    shorten_threshold = float(getattr(cfg, "temporal_bank_shorten_threshold", 1.0))
    shorten_marginal = float(getattr(cfg, "temporal_bank_shorten_marginal", 0.1))
    if shorten and output.gaussians.cov_t_fwd is None:  # split lifespans only
        raise ValueError("temporal_bank_shorten needs split lifespans (model.encoder.motion_encoder.lifespan_split)")
    if truncate and depth_threshold <= 0:
        raise ValueError("temporal_bank_truncate needs intra_gs_select_depth_threshold > 0")
    ref_depth = None
    if truncate:
        inf = lambda g: torch.full_like(g.t, float("inf"))
        if output.gaussians.t_end is None:
            output = replace(output, gaussians=replace(output.gaussians, t_end=inf(output.gaussians)))
        if history is not None and history.t_end is None:
            history = replace(history, t_end=inf(history))
    incoming_width = 0 if history is None else history.means.shape[1]
    incoming_end = None if history is None or not truncate else history.t_end.clone()
    incoming_fwd = None if history is None or not shorten else history.cov_t_fwd.clone()
    if depth_threshold > 0:
        if output.depth is None or output.depth.get("depth") is None:
            raise ValueError("intra_gs_select_depth_threshold needs the encoder's depth")
        ref_depth = output.depth["depth"].detach()
        if ref_depth.shape[:2] != images.shape[:2] or ref_depth.shape[-2:] != images.shape[-2:]:
            raise ValueError("Reference depth must match the context images [B, V, H, W]")
    chunks = chunk_view_indices(images.shape[1], num_cameras, num_chunks)
    counts = output.gaussian_chunk_counts or [output.gaussians.means.shape[1]]
    if len(counts) != len(chunks) or sum(counts) != output.gaussians.means.shape[1]:
        raise ValueError("Gaussian chunk metadata does not match context chunks")
    bsz = images.shape[0]
    parts, all_stats, all_masks, start = [], [], [], 0
    for k, (idx, count) in enumerate(zip(chunks, counts)):
        gs = slice_gaussians(output.gaussians, start, start + count)
        # gs_select_min_opacity: candidates below it are removed before selection (they neither cover
        # pixels in the selection renders nor can be selected); the output gathers the live `gs`.
        eligible = None
        gs_sel = gs
        if min_opacity > 0:
            eligible = gs.opacities.detach() >= min_opacity                              # [B, count]
            if gs.opacity_sh is not None:
                gs_sel = replace(gs_sel, opacity_sh=gs.opacity_sh.masked_fill(~eligible[..., None], 0))
            gs_sel = replace(gs_sel, opacities=torch.where(eligible, gs.opacities.detach(), torch.zeros_like(gs.opacities)))
        cameras = {key: output.camera_pose[key][:, idx] for key in ("extrinsic_c2w", "intrinsic")}
        counts = {}
        depth_k = None if ref_depth is None else ref_depth[:, idx]
        intra_masks, intra_stats = select_chunk_masks(
            gs_sel, images[:, idx], timestamps[:, idx], cameras, num_cameras, stride, decoder,
            threshold, cfg.intra_gs_select_recovery, alpha_threshold=alpha_threshold,
            ref_depth=depth_k, depth_threshold=depth_threshold, counts=counts,
            structure_threshold=structure_threshold, structure_window=structure_window)
        if eligible is not None:
            intra_masks = [m & eligible[b] for b, m in enumerate(intra_masks)]
        masks = []
        cut_fwd = None
        for b in range(bsz):
            if history is None:
                accepted, steps = intra_masks[b], []
            else:
                hist_b = take_sample(history, b, history.valid_mask[b] if history.valid_mask is not None
                                     else torch.ones(history.means.shape[1], dtype=torch.bool,
                                                     device=history.means.device))
                sample = {key: value[b:b + 1] for key, value in cameras.items()}
                dense_b = take_sample(gs_sel, b, torch.ones(count, dtype=torch.bool, device=gs.means.device))
                accepted, steps = chronological_mask(
                    dense_b,
                    intra_masks[b], hist_b, images[b:b + 1, idx], timestamps[b:b + 1, idx], sample,
                    num_cameras, stride, decoder, threshold, alpha_threshold,
                    None if depth_k is None else depth_k[b:b + 1], depth_threshold, counts, truncate, structure_threshold, structure_window,
                    fill_unallowed, free_first_frame, shorten, shorten_threshold, shorten_marginal, shorten_intra)
                if shorten_intra:   # this chunk's own GS cut during the bank stage
                    if cut_fwd is None:
                        cut_fwd = gs.cov_t_fwd.detach().clone()
                    cut_fwd[b] = dense_b.cov_t_fwd[0]
                if eligible is not None:
                    accepted = accepted & eligible[b]
                if truncate:   # write the sample's updated end times back into the (padded) history
                    valid = (history.valid_mask[b] if history.valid_mask is not None
                             else torch.ones(history.means.shape[1], dtype=torch.bool, device=history.means.device))
                    history.t_end[b, valid] = hist_b.t_end[0]
                if shorten:    # write the sample's shortened forward lifespans back
                    valid = (history.valid_mask[b] if history.valid_mask is not None
                             else torch.ones(history.means.shape[1], dtype=torch.bool, device=history.means.device))
                    history.cov_t_fwd[b, valid] = hist_b.cov_t_fwd[0]
            masks.append(accepted)
            stat = intra_stats[b]
            all_stats.append(dict(chunk=k, sample=b, candidates=stat["candidates"], unique=stat["unique"],
                                  recovery_added=stat["recovery_added"], intra_selected=stat["selected"],
                                  selected=int(accepted.sum()),
                                  bank_before=0 if history is None else int(
                                      history.means.shape[1] if history.valid_mask is None
                                      else history.valid_mask[b].sum()),
                                  chronological=steps,
                                  flag_rgb=counts.get("rgb", 0) / bsz, flag_depth_only=counts.get("depth_only", 0) / bsz,
                                  flag_structure_only=counts.get("structure_only", 0) / bsz))
        if (truncate or shorten) and history is not None:   # earlier chunks of this window get the updates
            offset_ = incoming_width
            for j, p in enumerate(parts):
                width = p.means.shape[1]
                upd = {}
                if truncate:
                    upd["t_end"] = history.t_end[:, offset_:offset_ + width].clone()
                if shorten:
                    upd["cov_t_fwd"] = history.cov_t_fwd[:, offset_:offset_ + width].clone()
                parts[j] = replace(p, **upd)
                offset_ += width
        part = compact_batch(gs if cut_fwd is None else replace(gs, cov_t_fwd=cut_fwd), masks)
        parts.append(part)
        all_masks.append(masks)
        history = part if history is None else cat_gaussians([history, part])
        start += count
    if truncate and incoming_end is not None and truncation_events is not None and history.gs_id is not None:
        changed = history.t_end[:, :incoming_width] < incoming_end
        if bool(changed.any()):
            truncation_events.append(("t_end", history.gs_id[:, :incoming_width][changed].detach().cpu(),
                                      history.t_end[:, :incoming_width][changed].detach().cpu()))
    if shorten and incoming_fwd is not None and truncation_events is not None and history.gs_id is not None:
        changed = history.cov_t_fwd[:, :incoming_width] < incoming_fwd
        if bool(changed.any()):
            truncation_events.append(("cov_t_fwd", history.gs_id[:, :incoming_width][changed].detach().cpu(),
                                      history.cov_t_fwd[:, :incoming_width][changed].detach().cpu()))
    return replace(output, gaussians=cat_gaussians(parts),
                   gaussian_chunk_counts=[p.means.shape[1] for p in parts],
                   intra_gs_selection_stats=all_stats, gs_selection_masks=all_masks), history


@torch.no_grad()
def prune_expired(bank, timestamp, decoder=None):
    """Drop GS whose effective opacity is exactly zero at `timestamp` and whose time centre lies
    before it: the temporal marginal only decreases after the centre, so they stay zero for every
    later chunk (lossless for chronological streaming). Detached banks only."""
    keep = []
    for b in range(bank.means.shape[0]):
        valid = bank.valid_mask[b] if bank.valid_mask is not None else torch.ones_like(bank.opacities[b], dtype=torch.bool)
        sample = take_sample(bank, b, torch.ones_like(valid))
        local = sample.local_time(timestamp.reshape(1, 1).to(sample.means.device))[0]
        dead = ~active_mask(sample, timestamp, decoder) & (local > sample.t[0])
        keep.append(valid & ~dead)
    return compact_batch(bank, keep)
