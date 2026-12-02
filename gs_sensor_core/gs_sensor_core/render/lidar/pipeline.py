"""Narrow public interface: pose (+ timestamp) in, xyz + intensity points
out. No ROS types, no PointCloud2 packing, no raydrop-threshold policy
decisions beyond the default -- mirrors `render/pipeline.py`'s
`CameraRasterizer` shape, see CLAUDE.md "Rendering core".
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from gsplat2d_rendering.culling import Octree
from gsplat2d_rendering.math_utils.rotations import quat_to_rotmat

from gs_sensor_core.frames import Pose
from gs_sensor_core.lidar_profiles.schema import LidarProfile
from gs_sensor_core.models.lidar_checkpoint_loader import RayDropPrior
from gs_sensor_core.models.lidar_gaussian_model import LidarGaussianModel
from gs_sensor_core.render.lidar.camera import build_lidar_cameras
from gs_sensor_core.render.lidar.culling import visible_leaf_mask_lidar_torch
from gs_sensor_core.render.lidar.pointcloud import pano_to_points
from gs_sensor_core.render.lidar.rasterizer import render_lidar_panorama
from gs_sensor_core.render.lidar.refine import RaydropRefineUNet, refine_raydrop

# Positional order matching LidarGaussianModel's raw-tensor fields -- used by
# _gather_leaf_slices below, same "raw tuple" convention
# gsplat2d_rendering's render/rasterizer.py (the camera-branch equivalent) uses.
_RAW_FIELDS = (
    "xyz", "raw_opacity", "raw_scaling", "raw_rotation",
    "features_dc", "features_rest", "raw_t", "raw_scaling_t", "velocity",
)


@dataclass
class LidarRenderResult:
    points_xyz: np.ndarray       # [K, 3] float32, metric meters, LiDAR-local frame
    intensity: np.ndarray        # [K] float32, ~[0, 1]
    num_returned: int            # points surviving the raydrop threshold
    num_rendered: int            # splats actually rendered this frame (post-prefilter)
    timings: dict[str, float] | None = None


class LidarRasterizer:
    """One instance per simulated LiDAR. Holds the loaded model + raydrop
    prior (+ optional refine UNet) + this sensor's profile; `render()` is
    the per-frame entry point.

    PRECONDITION when an octree is supplied: `model` must already be
    permuted into that octree's leaf-contiguous order via
    `model.reorder_(octree.flat_indices)` -- caller's job (see
    lidar_debug_node.py), same contract as the camera branch's
    `SplatRenderer`.

    Culling is the vertical-FOV-band broad phase only (see
    `render/lidar/culling.py`). The angular-size LOD path was removed
    with gsplat2d-rendering's LOD API (2b2cb9e): it was a net loss at
    accurate settings, see TODO.md's LiDAR section."""

    def __init__(self, model: LidarGaussianModel, raydrop_prior: RayDropPrior,
                 profile: LidarProfile, refine_unet: RaydropRefineUNet | None = None,
                 gs_scale: float = 1.0, dynamic: bool = False, device: str = "cuda",
                 raydrop_threshold: float = 0.5,
                 range_noise_stddev_m: float = 0.0, intensity_noise_stddev: float = 0.0,
                 octree: Octree | None = None, culling_enabled: bool = True,
                 culling_margin_deg: float = 5.0):
        """`range_noise_stddev_m`/`intensity_noise_stddev`: synthetic
        per-frame measurement noise -- 0.0 (default) disables each
        independently, same "empty/zero sentinel = off" convention as
        `refine_unet_path`. The trained field itself is smooth/deterministic
        (a continuous function fit by gradient descent across many real
        frames converges toward the mean return per ray direction, not the
        raw per-shot noise a real sensor has) -- see CLAUDE.md/TODO.md for
        why this doesn't come "for free" the way it might from a real
        capture. `range_noise_stddev_m` perturbs the *range* (radially,
        before unprojection), matching how real LiDAR accuracy specs are
        quoted (e.g. VLP-16's "+/-3cm"), not an isotropic 3D xyz jitter,
        which would distort the unprojection geometry unrealistically."""
        self.model = model
        self.raydrop_prior = raydrop_prior
        self.profile = profile
        self.refine_unet = refine_unet
        self.gs_scale = gs_scale
        self.dynamic = dynamic
        self.device = device
        self.raydrop_threshold = raydrop_threshold
        self.range_noise_stddev_m = range_noise_stddev_m
        self.intensity_noise_stddev = intensity_noise_stddev
        self.culling_margin_deg = culling_margin_deg

        self._has_octree = culling_enabled and octree is not None
        self.octree = octree
        self._node_aabbs_gpu = None
        self._node_offsets_gpu = None
        if self._has_octree:
            self._node_aabbs_gpu = torch.from_numpy(octree.node_aabbs).to(device)
            self._node_offsets_gpu = torch.from_numpy(octree.node_offsets).to(device)

    def _gather_leaf_slices(self, leaf_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Same single-index contiguous gather as the camera branch's
        `_gather_leaf_slices` (gsplat2d_rendering's render/rasterizer.py) --
        touches only the
        visible K points, never the full N. Returns a dict keyed by
        `_RAW_FIELDS` so the caller can build a `LidarGaussianModel`
        directly from it."""
        model = self.model
        visible = torch.nonzero(leaf_mask, as_tuple=True)[0]
        if visible.numel() == 0:
            return {name: getattr(model, name).new_zeros((0,) + getattr(model, name).shape[1:])
                    for name in _RAW_FIELDS}
        starts = self._node_offsets_gpu[visible]
        ends = self._node_offsets_gpu[visible + 1]
        lengths = ends - starts
        total = int(lengths.sum().item())
        idx = torch.repeat_interleave(starts, lengths) + (
            torch.arange(total, device=starts.device)
            - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
        )
        return {name: getattr(model, name)[idx] for name in _RAW_FIELDS}

    def _cull_and_gather(self, pose_gs: Pose) -> LidarGaussianModel:
        """Vertical-FOV-band broad phase -> gather visible leaves -> a new
        `LidarGaussianModel` built from the (possibly much smaller)
        result. See `render/lidar/culling.py`'s module docstring for why
        this replaces camera-style frustum culling for a panoramic sensor."""
        model = self.model
        r_w2c_fwd = torch.tensor(
            quat_to_rotmat(pose_gs.orientation).T, dtype=torch.float32, device=self.device)
        sensor_position = torch.tensor(pose_gs.position, dtype=torch.float32, device=self.device)

        leaf_vis = visible_leaf_mask_lidar_torch(
            self._node_aabbs_gpu, sensor_position, r_w2c_fwd,
            self.profile.vfov[0], self.profile.vfov[1], margin_deg=self.culling_margin_deg)

        raw = self._gather_leaf_slices(leaf_vis)

        return LidarGaussianModel(
            active_sh_degree=model.active_sh_degree, T=model.T, velocity_decay=model.velocity_decay,
            **raw,
        )

    def render(self, pose_gs: Pose, timestamp: float = 0.0, profile: bool = False) -> LidarRenderResult:
        """`pose_gs` must already be in GS-training space (see frames.py)
        and the LiDAR's optical-like frame convention -- see
        `render/lidar/camera.py`/`pointcloud.py` docstrings for the
        caveats on that convention. `timestamp` only matters for a
        dynamic-captured model (see `LidarGaussianModel.get_xyz_SHM`);
        `Crosslab_lidar` was trained static, so `0.0` is the only value
        exercised against real data so far."""
        timings: dict[str, float] | None = {} if profile else None
        t0 = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t0
            if timings is None:
                return
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            now = time.perf_counter()
            timings[name] = (now - t0) * 1000.0
            t0 = now

        cam_forward, cam_backward = build_lidar_cameras(pose_gs, self.profile, device=self.device)
        lap("build_camera")

        render_model = self.model
        if self._has_octree:
            render_model = self._cull_and_gather(pose_gs)
        lap("cull")

        with torch.no_grad():
            pano = render_lidar_panorama(
                render_model, self.raydrop_prior, cam_forward, cam_backward,
                timestamp=timestamp, dynamic=self.dynamic,
                scale_factor=self.profile.scale_factor,
            )
            lap("rasterize")

            raydrop = pano.raydrop
            if self.refine_unet is not None:
                raydrop = refine_raydrop(self.refine_unet, pano.raydrop, pano.intensity, pano.depth)
                lap("refine")

            depth = pano.depth * (raydrop <= self.raydrop_threshold).float()
            if self.range_noise_stddev_m > 0.0:
                valid = depth > 0.0
                noise_gs = torch.randn_like(depth) * (self.range_noise_stddev_m * self.gs_scale)
                depth = torch.where(valid, (depth + noise_gs).clamp_min(0.0), depth)
                lap("range_noise")

            points_xyz, points_intensity = pano_to_points(depth, pano.intensity, vfov=self.profile.vfov)
            lap("unproject")

            if self.intensity_noise_stddev > 0.0:
                points_intensity = points_intensity + torch.randn_like(points_intensity) * self.intensity_noise_stddev

            points_xyz = (points_xyz / self.gs_scale).cpu().numpy().astype(np.float32)
            points_intensity = points_intensity.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
            lap("copy_to_cpu")

        return LidarRenderResult(
            points_xyz=points_xyz, intensity=points_intensity,
            num_returned=points_xyz.shape[0], num_rendered=pano.num_rendered,
            timings=timings,
        )
