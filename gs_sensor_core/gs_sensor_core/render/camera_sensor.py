"""One simulated camera, end to end: world-frame optical pose in, the arrays a
real driver publishes out (RGB, depth in metres, depth in its wire encoding).

Shared by the phase-1 ROS node and the phase-2 Gazebo plugin, so the two
produce the same pixels from the same pose by construction. It composes:
model loading (+ octree reorder), the GS-training-frame transform,
`CameraRasterizer`, `LensDistortion` and `SensorNoise`. No ROS, no gz.
"""
from __future__ import annotations

import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from gsplat2d_rendering import load_gaussian_model, load_or_build_octree, resolve_ply_path

from gs_sensor_core.camera_profiles.schema import DEPTH_ENCODINGS, CameraProfile
from gs_sensor_core.frames import GSFrameTransform, Pose, load_gs_frame_transform
from gs_sensor_core.render.distortion import LensDistortion
from gs_sensor_core.render.noise import SensorNoise
from gs_sensor_core.render.pipeline import CameraRasterizer


@dataclass(frozen=True)
class CameraSensorOptions:
    """Load and render options. Defaults are the phase-1 node's."""
    # Model loading / compression (gsplat2d_rendering.load_gaussian_model)
    iterations: int = 30000
    sh_degree: int = -1
    compression_level: int = 0
    target_sh_degree: int = 1
    opacity_threshold: float = 0.0
    surfel_lowpass: bool | None = None  # None = the PLY header, else on
    # Rasterizer (gsplat2d-rendering README "Rendering options")
    max_sigma: float = 0.0
    near_crossing: bool = False
    supersample: int = 2
    # Culling
    culling_enabled: bool = True
    build_index: bool = False
    leaf_max: int = 5000
    # Output
    publish_depth: bool = True
    depth_encoding: str = ""  # "" = the profile's
    sensor_noise: bool = True
    noise_seed: int = -1      # < 0 = a fresh random stream each run


@dataclass
class CameraFrame:
    rgb: np.ndarray                   # (H, W, 3) uint8
    depth: np.ndarray | None          # (H, W) float32 metres, 0 = no return
    num_rendered: int
    render_s: float                   # render + lens + noise, wall time
    timings: dict = field(default_factory=dict)  # per stage, with profiling


def encode_depth(depth: np.ndarray, encoding: str) -> np.ndarray:
    """Depth in metres (0 = no measurement) -> its wire format, C-contiguous.
    "32FC1": float32 metres. "16UC1": uint16 millimetres, what the RealSense
    ROS driver publishes; 0 stays 0, and depth beyond 65.535 m (not
    representable) becomes 0."""
    if encoding == "16UC1":
        mm = np.rint(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0)
        mm[(mm < 0) | (mm > 65535)] = 0
        return np.ascontiguousarray(mm, dtype=np.uint16)
    if encoding == "32FC1":
        return np.ascontiguousarray(depth, dtype=np.float32)
    raise ValueError(f"depth encoding must be one of {DEPTH_ENCODINGS}, got {encoding!r}")


class _LoadedModel:
    """A model + its octree, already reordered for culling. Read-only once
    built, so several pipelines (cameras) can render from one copy."""

    def __init__(self, ply_path: str, options: CameraSensorOptions, log: Callable[[str], None]):
        log(f"Loading Gaussian-splat model from {ply_path} ...")
        self.model = load_gaussian_model(
            ply_path,
            sh_degree=options.sh_degree,
            compression_level=options.compression_level,
            target_sh_degree=options.target_sh_degree,
            opacity_threshold=options.opacity_threshold,
            surfel_lowpass=options.surfel_lowpass,
        )
        self.octree = None
        if options.culling_enabled:
            self.octree = load_or_build_octree(
                ply_path,
                self.model.get_xyz.detach().cpu().numpy(),
                leaf_max=options.leaf_max,
                build_index=options.build_index,
                opacity_threshold=options.opacity_threshold,
            )
        # None = no cached index and build_index off: the library has
        # already warned, and the renderer runs without culling.
        if self.octree is not None:
            # Required by the renderer's contiguous-slice gather: without it
            # leaf j's splats aren't at model.xyz[node_offsets[j]:...] and
            # culling silently renders the wrong splats (CLAUDE.md).
            perm = torch.from_numpy(self.octree.flat_indices).long().to(self.model.xyz.device)
            self.model.reorder_(perm)


# Models currently in use, keyed by everything that changes what gets
# loaded. Weak values: the model is freed when its last pipeline goes.
_MODELS: "weakref.WeakValueDictionary[tuple, _LoadedModel]" = weakref.WeakValueDictionary()
_MODELS_LOCK = threading.Lock()


def _shared_model(ply_path: str, options: CameraSensorOptions, log: Callable[[str], None]) -> _LoadedModel:
    o = options
    key = (os.path.realpath(ply_path), o.sh_degree, o.compression_level, o.target_sh_degree, o.opacity_threshold,
           o.surfel_lowpass, o.culling_enabled, o.leaf_max if o.culling_enabled else None,
           o.build_index if o.culling_enabled else None)
    with _MODELS_LOCK:
        loaded = _MODELS.get(key)
        if loaded is None:
            loaded = _LoadedModel(ply_path, options, log)
            _MODELS[key] = loaded
        else:
            log(f"Sharing the already loaded model {ply_path}")
        return loaded


class CameraSensorPipeline:
    """One camera. Cameras on the same model file with the same load options
    share one loaded copy (GPU memory), each with its own rasterizer, lens
    and noise stream."""

    def __init__(self, model_path: str, profile: CameraProfile,
                 gs_transform: GSFrameTransform | None = None,
                 options: CameraSensorOptions = CameraSensorOptions(),
                 log: Callable[[str], None] = print):
        self.profile = profile
        self.options = options
        self.gs_transform = gs_transform or GSFrameTransform.identity()
        self.depth_encoding = options.depth_encoding or profile.depth_encoding
        if self.depth_encoding not in DEPTH_ENCODINGS:
            raise ValueError(f"depth_encoding must be one of {DEPTH_ENCODINGS}, got {self.depth_encoding!r}")

        # A direct .ply, or a training model directory resolved via
        # `iterations` (gsplat2d_rendering.io.paths.resolve_ply_path).
        ply_path = resolve_ply_path(model_path, iterations=options.iterations)
        self._loaded = _shared_model(ply_path, options, log)  # keeps it alive
        model, octree = self._loaded.model, self._loaded.octree
        self.total_splats = model.num_points

        # Distortion is a warp after a pinhole render of a canvas covering
        # every ray the distorted camera sees (render/distortion.py).
        self.lens = LensDistortion(profile)
        if not self.lens.is_identity:
            rp = self.lens.render_profile
            log(f"{profile.distortion_model} lens: rendering a {rp.width}x{rp.height} pinhole "
                f"canvas (scale {self.lens.canvas_scale:.2f}) and warping it")
        self.noise = SensorNoise(profile, seed=None if options.noise_seed < 0 else options.noise_seed)
        self.apply_noise = options.sensor_noise and self.noise.enabled
        self.rasterizer = CameraRasterizer(
            model, self.lens.render_profile,
            gs_scale=self.gs_transform.scale,
            publish_depth=options.publish_depth,
            octree=octree,
            culling_enabled=options.culling_enabled,
            max_sigma=options.max_sigma,
            near_crossing=options.near_crossing,
            supersample=options.supersample,
        )

    @classmethod
    def from_paths(cls, model_path: str, profile_path: str, gs_frame_transform_path: str = "",
                   log: Callable[[str], None] = print, **options) -> "CameraSensorPipeline":
        """Everything from files and plain values (the Gazebo plugin's entry)."""
        profile = CameraProfile.from_yaml(profile_path)
        transform = (load_gs_frame_transform(gs_frame_transform_path)
                     if gs_frame_transform_path else GSFrameTransform.identity())
        return cls(model_path, profile, transform, CameraSensorOptions(**options), log=log)

    def render(self, pose_world: Pose, profiling: bool = False) -> CameraFrame:
        """`pose_world`: the optical frame (x right, y down, z forward) in the
        world frame; the GS-training-frame transform is applied here."""
        pose_gs = self.gs_transform.apply(pose_world)
        t0 = time.perf_counter()
        result = self.rasterizer.render(pose_gs, profile=profiling)
        rgb, depth = self.lens.apply(result.rgb, result.depth)
        if self.apply_noise:
            rgb, depth = self.noise.apply(rgb, depth)
        return CameraFrame(rgb=rgb, depth=depth, num_rendered=result.num_rendered,
                           render_s=time.perf_counter() - t0, timings=result.timings or {})

    def render_encoded(self, position, orientation_xyzw) -> tuple[np.ndarray, np.ndarray | None, int, float]:
        """Plain-array entry for the Gazebo plugin: (rgb uint8 HxWx3,
        depth in `depth_encoding` or None, num_rendered, render seconds),
        all C-contiguous."""
        frame = self.render(Pose(position=np.asarray(position, dtype=np.float64),
                                 orientation=np.asarray(orientation_xyzw, dtype=np.float64)))
        depth = encode_depth(frame.depth, self.depth_encoding) if frame.depth is not None else None
        return np.ascontiguousarray(frame.rgb), depth, frame.num_rendered, frame.render_s
