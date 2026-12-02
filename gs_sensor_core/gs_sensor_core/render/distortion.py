"""Lens distortion as a post-render warp. The rasterizer only renders ideal
pinhole images; this module turns one into what a camera with the
profile's `distortion_model` + `distortion_coeffs` would see.

How: once, at construction, every output pixel is undistorted (OpenCV's
iterative inverse of the profile's model) to the ray it sees. A pinhole
"canvas" profile is sized to cover all those rays, the rasterizer renders
that canvas, and `apply()` resamples it with a precomputed remap table.
RGB is bilinear. Depth is nearest-neighbour, so depth edges get no
in-between values; its value needs no conversion, since z along the optical
axis is the same in the pinhole and the distorted camera (same frame).

Conventions are ROS `CameraInfo`/OpenCV: pixel (i, j) centred at (i, j).
See docs/coordinate_frames.md.

Limit: a pinhole canvas cannot hold rays at or beyond 90 degrees off-axis,
and grows fast before that. Fields of view are capped at
`MAX_HALF_FOV_DEG` off-axis; the canvas resolution is lowered (fewer
pixels per ray at the centre) when the full-resolution canvas would exceed
`max_canvas_factor` times the output's pixel count.
"""
from __future__ import annotations

import dataclasses
import math

import cv2
import numpy as np

from gs_sensor_core.camera_profiles.schema import CameraProfile

MAX_HALF_FOV_DEG = 80.0
_MAX_REPROJ_ERR_PX = 0.05
_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-10)


def _undistort_pixels(profile: CameraProfile, pts: np.ndarray) -> np.ndarray:
    """[N, 2] distorted pixel coords -> [N, 2] undistorted normalized coords
    (x/z, y/z). Raises if the inverse doesn't reproject to within
    `_MAX_REPROJ_ERR_PX` (coefficients outside the model's invertible range
    over this image)."""
    k = np.array([[profile.fx, 0, profile.cx], [0, profile.fy, profile.cy], [0, 0, 1]], np.float64)
    d = np.asarray(profile.distortion_coeffs, np.float64)
    src = pts.reshape(-1, 1, 2).astype(np.float64)
    zero = np.zeros(3)
    if profile.distortion_model == "equidistant":
        xy = cv2.fisheye.undistortPoints(src, k, d, criteria=_CRITERIA).reshape(-1, 2)
        obj = np.concatenate([xy, np.ones((len(xy), 1))], 1).reshape(-1, 1, 3)
        back, _ = cv2.fisheye.projectPoints(obj, zero, zero, k, d)
    else:
        xy = cv2.undistortPointsIter(src, k, d, None, None, _CRITERIA).reshape(-1, 2)
        obj = np.concatenate([xy, np.ones((len(xy), 1))], 1)
        back, _ = cv2.projectPoints(obj, zero, zero, k, d)
    err = np.linalg.norm(back.reshape(-1, 2) - pts, axis=1)
    if not np.all(np.isfinite(xy)) or err.max() > _MAX_REPROJ_ERR_PX:
        raise ValueError(
            f"{profile.distortion_model} coefficients {profile.distortion_coeffs} can't be inverted "
            f"over the {profile.width}x{profile.height} image (max reprojection error "
            f"{np.nanmax(err):.3g} px); check the calibration")
    return xy


class LensDistortion:
    """One per camera. `render_profile` is the pinhole profile to build the
    `CameraRasterizer` with; `apply()` warps its output into this
    profile's distorted image. With an ideal-pinhole profile,
    `render_profile` is the profile itself and `apply()` is a no-op."""

    def __init__(self, profile: CameraProfile, max_canvas_factor: float = 4.0):
        self.profile = profile
        self.is_identity = profile.is_pinhole
        self.canvas_scale = 1.0
        if self.is_identity:
            self.render_profile = profile
            return

        w, h = profile.width, profile.height
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        pts = np.stack([u.ravel(), v.ravel()], 1)
        too_wide = ValueError(
            f"{profile.distortion_model} profile sees rays more than {MAX_HALF_FOV_DEG:.0f} degrees "
            "off-axis; a pinhole render can't cover that field of view")
        if profile.distortion_model == "equidistant":
            # Check the field of view before inverting: the inverse fails
            # anyway past 90 degrees, with a less useful message.
            theta = np.linspace(0.0, math.pi / 2, 4000)
            k1, k2, k3, k4 = profile.distortion_coeffs
            t2 = theta * theta
            theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            r_d = np.hypot((pts[:, 0] - profile.cx) / profile.fx, (pts[:, 1] - profile.cy) / profile.fy).max()
            if np.all(np.diff(theta_d) > 0) and r_d > np.interp(math.radians(MAX_HALF_FOV_DEG), theta, theta_d):
                raise too_wide
        xy = _undistort_pixels(profile, pts)
        if np.hypot(xy[:, 0], xy[:, 1]).max() > math.tan(math.radians(MAX_HALF_FOV_DEG)):
            raise too_wide

        (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
        margin = 2.0  # px, so bilinear taps at the border stay inside the canvas
        full = (profile.fx * (x1 - x0) + 2 * margin) * (profile.fy * (y1 - y0) + 2 * margin)
        scale = min(1.0, math.sqrt(max_canvas_factor * w * h / full))
        fx, fy = profile.fx * scale, profile.fy * scale
        cx, cy = margin - fx * x0, margin - fy * y0
        cw = int(math.ceil(fx * (x1 - x0) + 2 * margin)) + 1
        ch = int(math.ceil(fy * (y1 - y0) + 2 * margin)) + 1
        self.render_profile = dataclasses.replace(
            profile, width=cw, height=ch, fx=fx, fy=fy, cx=cx, cy=cy,
            distortion_model="plumb_bob", distortion_coeffs=(0.0,) * 5)
        self.canvas_scale = scale
        self._map_x = (fx * xy[:, 0] + cx).astype(np.float32).reshape(h, w)
        self._map_y = (fy * xy[:, 1] + cy).astype(np.float32).reshape(h, w)

    def apply(self, rgb: np.ndarray, depth: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        """Canvas RGB (uint8 HWC) + depth (float32 HW, or None) -> the
        distorted camera's RGB + depth at the profile's resolution."""
        if self.is_identity:
            return rgb, depth
        rgb = cv2.remap(rgb, self._map_x, self._map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if depth is not None:
            depth = cv2.remap(depth, self._map_x, self._map_y, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT)
        return rgb, depth
