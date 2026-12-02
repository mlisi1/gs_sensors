"""Sensor noise, applied to the final (post-distortion) RGB + depth. The
rendered images are noise-free; this makes them look like the profile's
`depth_noise` / `rgb_noise` sections say the real sensor does. A profile
without those sections passes through untouched.

Depth (active stereo, e.g. RealSense D400), in this order:
1. Occlusion: a rectified stereo pair with the second imager `baseline_m`
   to the right sees pixel u of the reference image at u - d(u), with
   d = fx * baseline_m / z in this image's pixels. Pixel u is invisible to
   the second imager when a pixel further right lands at or left of it
   (it's in front), or when u - d(u) falls off the second image. Those
   pixels become 0, like the real sensor's shadow band left of near objects
   and its invalid strip on the left edge.
2. Noise in disparity: z' = f B / (f B / z + n), n ~ N(0, subpixel_rms),
   with f the stereo imagers' own focal length. Depth RMS is then
   z^2 * subpixel_rms / (f B) to first order, Intel's D400 model.
3. Range: measured depth outside [min_depth_m, max_depth_m] becomes 0.

Approximations: a real D400 computes depth in its left infrared imager and
re-projects it into the colour camera, while here the reference is the
colour camera itself, so shadow bands can sit a few pixels off. With lens
distortion, the occlusion shift uses the profile's fx everywhere.

RGB: shot + read noise in linear light, variance = shot * I + read^2. It is
applied in sRGB space to first order: the per-value std in linear light
times the slope of the sRGB curve, looked up per uint8 value.

Random numbers come from a torch generator on `device` (the GPU by
default): drawing ~1M normals with numpy costs ~7 ms per frame.
"""
from __future__ import annotations

import numpy as np
import torch

from gs_sensor_core.camera_profiles.schema import CameraProfile


def _srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb_slope(lin: np.ndarray) -> np.ndarray:
    """d(sRGB)/d(linear) at `lin`."""
    lin = np.maximum(lin, 1e-6)
    return np.where(lin <= 0.0031308, 12.92, 1.055 / 2.4 * lin ** (1 / 2.4 - 1))


def stereo_occlusion_mask(depth: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    """True where a second imager `baseline_m` to the right can't see the
    pixel. `depth` in meters, 0 = no hit (treated as infinitely far: it
    never hides anything, and can't be seen behind anything)."""
    h, w = depth.shape
    with np.errstate(divide="ignore"):
        disp = np.where(depth > 0, fx * baseline_m / depth, 0.0)
    x2 = np.arange(w, dtype=np.float64)[None, :] - disp
    # Smallest x2 among the pixels strictly to the right of each pixel.
    right_min = np.minimum.accumulate(x2[:, ::-1], axis=1)[:, ::-1]
    right_min = np.concatenate([right_min[:, 1:], np.full((h, 1), np.inf)], axis=1)
    return (right_min <= x2) | (x2 < -0.5)


class SensorNoise:
    """One per camera; `apply()` once per frame. `seed=None` draws a fresh
    random stream; an int makes runs repeatable."""

    def __init__(self, profile: CameraProfile, seed: int | None = None, device: str = "cuda"):
        self.depth = profile.depth_noise
        self.rgb = profile.rgb_noise
        self.fx = profile.fx
        self.enabled = self.depth is not None or self.rgb is not None
        self.device = device
        self._gen = torch.Generator(device=device)
        if seed is None:
            self._gen.seed()
        else:
            self._gen.manual_seed(seed)
        self._rgb_std = None
        if self.rgb is not None:
            lin = _srgb_to_linear(np.arange(256) / 255.0)
            std_lin = np.sqrt(self.rgb.shot * lin + self.rgb.read ** 2)
            self._rgb_std = torch.tensor(std_lin * _srgb_slope(lin) * 255.0, dtype=torch.float32, device=device)

    def _randn(self, shape) -> torch.Tensor:
        return torch.randn(shape, generator=self._gen, device=self.device, dtype=torch.float32)

    def apply(self, rgb: np.ndarray, depth: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        if self.rgb is not None:
            img = torch.from_numpy(rgb).to(self.device)
            noisy = img.float() + self._rgb_std[img.long()] * self._randn(img.shape)
            rgb = noisy.round_().clamp_(0, 255).to(torch.uint8).cpu().numpy()
        if self.depth is not None and depth is not None:
            depth = self._apply_depth(depth)
        return rgb, depth

    def _apply_depth(self, depth: np.ndarray) -> np.ndarray:
        cfg = self.depth
        valid = depth > 0
        if cfg.occlusion:
            valid &= ~stereo_occlusion_mask(depth, self.fx, cfg.baseline_m)
        fb = cfg.focal_px * cfg.baseline_m
        out = np.zeros_like(depth)
        disp = fb / depth[valid] + cfg.subpixel_rms * self._randn(int(valid.sum())).cpu().numpy()
        z = np.where(disp > 0, fb / np.maximum(disp, 1e-12), 0.0).astype(depth.dtype)
        if cfg.min_depth_m > 0:
            z[z < cfg.min_depth_m] = 0
        if cfg.max_depth_m > 0:
            z[z > cfg.max_depth_m] = 0
        out[valid] = z
        return out
