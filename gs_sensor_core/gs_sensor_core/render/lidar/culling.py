"""LiDAR-specific broad-phase visibility test, built on the same generic
octree the camera branch uses (`gsplat2d_rendering.culling.Octree`/
`build_octree`/`load_or_build_octree` -- imported here, not duplicated).

A camera-style frustum test doesn't apply: a LiDAR pose's two panoramic
passes (`render/lidar/camera.py`) together already cover the full
360-degree azimuth, so excluding splats *by direction* has limited payoff
-- the only genuinely "invisible" region is outside the (narrow) vertical
FOV band, tested by `visible_leaf_mask_lidar_torch` below. The dominant
cost is splat *count* (most splats are finer than one ray's angular
pitch); the angular-size LOD that targeted it was removed together with
gsplat2d-rendering's LOD API, see TODO.md's LiDAR section.
"""
from __future__ import annotations


def visible_leaf_mask_lidar_torch(node_aabbs, sensor_position, r_w2c,
                                   vfov_min_deg: float, vfov_max_deg: float,
                                   margin_deg: float = 5.0):
    """Broad-phase vertical-FOV-band test, vectorized over all leaves ->
    [L] bool. For each leaf, computes the elevation angle (in the sensor's
    own local optical frame, matching the vendored kernel's own
    `theta = atan2(sqrt(x^2+z^2), -y)` convention, re-expressed here as
    `elevation_deg = 90 - degrees(theta)` so +90 = straight up, -90 =
    straight down, 0 = horizon -- the same sign convention `LidarProfile`'s
    own `vfov` already uses) at each of the leaf's 8 AABB corners, and
    keeps the leaf if that corner-derived [min, max] elevation range
    overlaps `[vfov_min_deg - margin_deg, vfov_max_deg + margin_deg]`.

    `r_w2c`: the FORWARD pass's world-to-sensor-local rotation (3x3, e.g.
    from `render/lidar/camera.py`'s own `r_w2c_fwd`) -- NOT camera-specific
    per pass: the backward pass's local frame only flips the local X/Z axes
    (`_FLIP_LOCAL_XZ` in camera.py), which leaves elevation (a function of
    local Y and sqrt(x^2+z^2), both invariant to X/Z sign flips) identical
    for both passes, so one shared test correctly covers both.

    Corner-based min/max is a standard, but not perfectly exact, bound
    (elevation is a nonlinear function of position; an AABB whose interior
    passes directly over/under the sensor could in principle have an
    interior extremum no corner captures) -- the same category of
    approximation `culling.py`'s own Gribb-Hartmann corner test makes for
    camera frustum culling, not treated as exact there either. `margin_deg`
    is the deliberate conservative buffer for this, tune from what's
    actually visible at the vfov edges, not derived from splat scale."""
    import torch

    device = node_aabbs.device
    aabb_min = node_aabbs[:, :3]  # [L, 3]
    aabb_max = node_aabbs[:, 3:]  # [L, 3]

    # 8 corners per leaf via a fixed (min/max)-per-axis selector, [8, 3] bool.
    sel = torch.tensor(
        [[i, j, k] for i in range(2) for j in range(2) for k in range(2)],
        device=device, dtype=torch.bool,
    )
    corners = torch.where(
        sel.unsqueeze(0), aabb_max.unsqueeze(1), aabb_min.unsqueeze(1)
    )  # [L, 8, 3]

    delta = corners - sensor_position.view(1, 1, 3)  # [L, 8, 3]
    local = torch.einsum('ij,lkj->lki', r_w2c, delta)  # r_w2c @ delta per corner
    lx, ly, lz = local[..., 0], local[..., 1], local[..., 2]
    theta = torch.atan2(torch.sqrt(lx * lx + lz * lz), -ly)  # [L, 8], radians
    elevation_deg = 90.0 - torch.rad2deg(theta)

    leaf_elev_min = elevation_deg.amin(dim=1)  # [L]
    leaf_elev_max = elevation_deg.amax(dim=1)  # [L]

    return (leaf_elev_max >= vfov_min_deg - margin_deg) & (leaf_elev_min <= vfov_max_deg + margin_deg)
