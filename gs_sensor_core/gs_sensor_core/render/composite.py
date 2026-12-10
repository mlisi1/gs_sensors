"""Overlay compositing: things the splat model doesn't contain (robots, people,
objects spawned in the simulator), rendered elsewhere from the same camera,
merged into the splat render by depth.

The overlay is an RGB + depth image of only those things, from the same pose
and with the same pinhole intrinsics as the splat render's canvas (before lens
distortion). A pixel takes the overlay where the overlay has a surface and
that surface is nearer than the splat surface (or the splats have none):
plain z-buffering, so splat geometry in front of an object hides it and an
object in front of the splats hides them.
"""
from __future__ import annotations

import numpy as np


def composite_overlay(rgb: np.ndarray, depth: np.ndarray | None,
                      overlay_rgb: np.ndarray, overlay_depth: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Merge an overlay into a splat render, in place where possible.

    rgb: (H, W, 3) uint8; depth: (H, W) float32 metres, 0 = no surface (or
    None: no splat depth, the overlay then always wins where it has a
    surface). overlay_rgb: (H, W, 3) uint8; overlay_depth: (H, W) float32
    metres along the optical axis, inf / nan / <= 0 = nothing there.
    Returns (rgb, depth, overlay pixels used)."""
    if overlay_rgb.shape != rgb.shape or overlay_depth.shape != rgb.shape[:2]:
        raise ValueError(f"overlay {overlay_rgb.shape} / {overlay_depth.shape} doesn't match the "
                         f"render canvas {rgb.shape}")
    has = np.isfinite(overlay_depth) & (overlay_depth > 0)
    if depth is not None:
        has &= (depth <= 0) | ~np.isfinite(depth) | (overlay_depth < depth)
    count = int(has.sum())
    if count == 0:
        return rgb, depth, 0
    if not rgb.flags.writeable:
        rgb = rgb.copy()
    rgb[has] = overlay_rgb[has]
    if depth is not None:
        if not depth.flags.writeable:
            depth = depth.copy()
        depth[has] = overlay_depth[has]
    return rgb, depth, count


def composite_layers(rest_rgb: np.ndarray, rest_alpha: np.ndarray, rest_depth: np.ndarray | None,
                     ground_rgb: np.ndarray, ground_depth: np.ndarray | None,
                     overlay_rgb: np.ndarray | None = None, overlay_depth: np.ndarray | None = None,
                     device: str = "cuda") -> tuple[np.ndarray, np.ndarray | None, int]:
    """The ground as a separate layer (render/ground_layer.py): the rest of
    the splats, with their alpha, over the overlay, over the ground. The
    ground never hides the overlay; the rest still does, by depth, and a
    half-transparent rest pixel in front of the overlay blends over it like
    it blends over the ground.

    rest_rgb / ground_rgb: (H, W, 3) uint8, premultiplied (rendered on
    black); rest_alpha: (H, W) in [0, 1]; depths: (H, W) float32 metres,
    0 = none (None = not rendered). Overlay as in composite_overlay, or
    None. Depth per pixel: the rest's where it is mostly opaque (alpha >=
    0.5), else whatever is behind it. Returns (rgb, depth, overlay pixels
    used). Runs on `device` (torch): ~10x faster than numpy at 640x480."""
    import torch

    if overlay_rgb is not None and (overlay_rgb.shape != rest_rgb.shape
                                    or overlay_depth.shape != rest_rgb.shape[:2]):
        raise ValueError(f"overlay {overlay_rgb.shape} / {overlay_depth.shape} doesn't match the "
                         f"render canvas {rest_rgb.shape}")
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
    with torch.no_grad():
        alpha = t(rest_alpha).float()
        a = alpha[..., None]
        back = t(ground_rgb).float()
        opaque = alpha >= 0.5
        with_depth = rest_depth is not None and ground_depth is not None
        rd = t(rest_depth).float() if rest_depth is not None else None
        bd = t(ground_depth).float() if with_depth else None
        used = 0
        if overlay_rgb is not None:
            od = t(overlay_depth).float()
            has = torch.isfinite(od) & (od > 0)
            # In front of the rest's surface (or no rest surface): the
            # overlay covers the rest too.
            front = has & ((rd <= 0) | (od < rd)) if rd is not None else has
            back = torch.where(has[..., None], t(overlay_rgb).float(), back)
            a = torch.where(front[..., None], torch.zeros_like(a), a)
            if with_depth:
                bd = torch.where(has, od, bd)
            opaque = opaque & ~front
            used_t = front.sum() + (has & ~front & ~opaque).sum()
        rest = torch.where(a > 0, t(rest_rgb).float(), torch.zeros_like(back))
        rgb = (rest + (1.0 - a) * back).clamp_(0, 255).round_().to(torch.uint8)
        depth = None
        if with_depth:
            depth = torch.where((opaque & (rd > 0)) | (bd <= 0), rd, bd)
            depth = depth.cpu().numpy()
        if overlay_rgb is not None:
            used = int(used_t)
        return rgb.cpu().numpy(), depth, used
