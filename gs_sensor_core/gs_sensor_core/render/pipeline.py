"""Narrow public interface: pose in, RGB (+ depth) out. No ROS types, no
image-processing decisions (JPEG quality, distortion, etc.) -- see CLAUDE.md
"Rendering core". Thin adapter over gsplat2d_rendering.render.pipeline.Renderer
(vendored at gs_sensor_core/third_party/gsplat2d-rendering) -- the actual
rasterization/culling implementation lives there now, this class only
translates Pose/CameraProfile into a gsplat2d_rendering Camera (_build_camera
below) and converts the library's model-space-units depth into this
project's metric meters via `gs_scale` (see frames.py's GSFrameTransform).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gsplat2d_rendering.camera import Camera, Intrinsics
from gsplat2d_rendering.culling import Octree
from gsplat2d_rendering.math_utils.rotations import quat_to_rotmat
from gsplat2d_rendering.model import GaussianModel
from gsplat2d_rendering.render.pipeline import Renderer

from gs_sensor_core.camera_profiles.schema import CameraProfile
from gs_sensor_core.frames import Pose


@dataclass
class RenderResult:
    rgb: np.ndarray             # (H, W, 3) uint8
    depth: np.ndarray | None    # (H, W) float32, metric meters
    num_rendered: int           # splats actually rendered this frame (post-culling)
    timings: dict[str, float] | None = None  # stage -> ms, only populated when profile=True
    alpha: np.ndarray | None = None  # (H, W) float32 coverage, only with with_alpha


def _build_camera(pose_gs: Pose, profile: CameraProfile, device: str) -> Camera:
    """`pose_gs` must already be in GS-training space and the optical-frame
    axis convention (x-right, y-down, z-forward) -- see frames.py. See
    gsplat2d_rendering.camera's module docstring for the exact matrix/axis
    convention this builds against. The library's rasterizer and culling
    frustum both model the principal point, but centre pixel (i, j) at
    (i + 0.5, j + 0.5), while the profile (like ROS CameraInfo and OpenCV)
    centres it at (i, j): add 0.5 to convert. The profile must be pinhole;
    lens distortion is a separate warp (render/distortion.py)."""
    # Normalise: a quaternion off unit length by ~1e-7 already gives a
    # non-orthonormal matrix that flips edge pixels.
    q = np.asarray(pose_gs.orientation, dtype=np.float64)
    r_c2w = quat_to_rotmat(q / np.linalg.norm(q))
    intrinsics = Intrinsics(width=profile.width, height=profile.height, fx=profile.fx, fy=profile.fy,
                            cx=profile.cx + 0.5, cy=profile.cy + 0.5)
    return Camera.from_c2w(r_c2w, pose_gs.position, intrinsics, device=device)


class CameraRasterizer:
    """One instance per simulated camera. Holds the loaded model + this
    camera's intrinsics profile; `render()` is the per-frame entry point."""

    def __init__(self, model: GaussianModel, profile: CameraProfile,
                 gs_scale: float = 1.0, publish_depth: bool = True, device: str = "cuda",
                 octree: Octree | None = None, culling_enabled: bool = True,
                 max_sigma: float = 0.0, near_crossing: bool = False, supersample: int = 1,
                 with_alpha: bool = False):
        """max_sigma/near_crossing/supersample are the library Renderer's
        own options, passed straight through (see gsplat2d-rendering's
        README "Rendering options"). All off by default, matching the
        library. `supersample=k` renders k*W x k*H and box-averages RGB
        back (the fix for shimmer from point-sampled sub-pixel splats);
        depth is the nearest sub-sample that hit something, never a mean,
        so depth edges get no in-between "flying pixels". `with_alpha`:
        also return per-pixel coverage (the library's extras), to composite
        this render over something else (render/ground_layer.py)."""
        if not profile.is_pinhole:
            raise ValueError("CameraRasterizer renders pinhole only; build it with "
                             "LensDistortion(profile).render_profile and warp with .apply()")
        self.profile = profile
        self.gs_scale = gs_scale
        self.publish_depth = publish_depth
        self.device = device
        self._renderer = Renderer(
            model, device=device, with_depth=publish_depth, octree=octree, culling_enabled=culling_enabled,
            max_sigma=max_sigma, near_crossing=near_crossing, supersample=supersample,
            with_extras=with_alpha)

    def render(self, pose_gs: Pose, profile: bool = False) -> RenderResult:
        """`pose_gs` must already be in GS-training space (see frames.py) and
        in the optical-frame axis convention. `profile=True` breaks down
        render time by stage (see RenderResult.timings) at the cost of extra
        torch.cuda.synchronize() calls -- wire it to the same debug flag
        that already gates the total-time log line, not a hot-path default."""
        camera = _build_camera(pose_gs, self.profile, device=self.device)
        # enable_profiling()/disable_profiling() are just a bool flag flip on
        # the underlying SplatRenderer -- cheap enough to toggle every frame
        # rather than requiring the caller to manage it separately.
        if profile:
            self._renderer.enable_profiling()
        else:
            self._renderer.disable_profiling()
        output = self._renderer.render(camera)
        depth = (output.depth / self.gs_scale) if output.depth is not None else None
        timings = self._renderer.get_last_timings() if profile else None
        return RenderResult(rgb=output.rgb, depth=depth, num_rendered=output.num_rendered, timings=timings,
                            alpha=output.alpha)
