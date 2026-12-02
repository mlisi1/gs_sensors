"""Phase 1 standalone ROS 2 debug node: renders simulated camera frames from a
trained 2DGS model at the pose of a robot moving in Gazebo, and publishes them
like a real camera driver would. See CLAUDE.md "Phase 1 -- debug node".

This file only does parameter declarations, the timer callback, and
delegation into gs_sensor_core + ros_conversions -- no rendering math or
frame algebra here, that lives in gs_sensor_core.
"""
from __future__ import annotations

import time

import rclpy
import torch
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

from gsplat2d_rendering import load_gaussian_model, load_or_build_octree, resolve_ply_path

from gs_sensor_core.camera_profiles.schema import CameraProfile
from gs_sensor_core.frames import GSFrameTransform, load_gs_frame_transform
from gs_sensor_core.render import CameraRasterizer, LensDistortion, SensorNoise

from gs_sensors_ros import debug_view
from gs_sensors_ros.pose_source import make_pose_source
from gs_sensors_ros.ros_conversions import (
    DEPTH_ENCODINGS, depth_to_image_msg, profile_to_camera_info, rgb_to_image_msg)


class CameraDebugNode(Node):

    def __init__(self):
        super().__init__("camera_debug_node")

        # Model loading / compression
        self.declare_parameter("ply_path", "")
        self.declare_parameter("iterations", 30000)
        self.declare_parameter("sh_degree", -1)
        self.declare_parameter("compression_level", 0)
        self.declare_parameter("target_sh_degree", 1)
        self.declare_parameter("opacity_threshold", 0.0)
        # "auto" = the PLY's `comment surfel_lowpass` header, else on; see
        # gsplat2d_rendering.io.ply.load_gaussian_model.
        self.declare_parameter("surfel_lowpass", "auto")

        # Rasterizer options (gsplat2d-rendering README "Rendering options")
        self.declare_parameter("max_sigma", 0.0)
        self.declare_parameter("near_crossing", False)
        # k x k supersampling, the anti-shimmer fix (see TODO.md "Rendering
        # fidelity"); 1 = off.
        self.declare_parameter("supersample", 2)

        # Culling (see gsplat2d_rendering's culling/, render/rasterizer.py)
        self.declare_parameter("culling_enabled", True)
        self.declare_parameter("build_index", False)
        self.declare_parameter("leaf_max", 5000)

        # Camera / pose source
        self.declare_parameter("camera_profile", "")
        self.declare_parameter("gs_frame_transform", "")
        self.declare_parameter("pose_source", "ground_truth")
        self.declare_parameter("ground_truth_topic", "pose")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("camera_frame", "")
        self.declare_parameter("publish_depth", True)
        # "32FC1" float meters or "16UC1" integer mm; "" = the profile's
        # depth_encoding (realsense_d435.yaml: 16UC1, like the real driver).
        self.declare_parameter("depth_encoding", "")
        # Apply the profile's depth_noise / rgb_noise sections (if any);
        # noise_seed < 0 = a fresh random stream each run.
        self.declare_parameter("sensor_noise", True)
        self.declare_parameter("noise_seed", -1)

        # Debug / diagnostics
        self.declare_parameter("debug", False)
        self.declare_parameter("enable_profiling", False)
        self.declare_parameter("debug_view", False)
        self.declare_parameter("debug_view_max_depth_m", 10.0)

        ply_path_param = self.get_parameter("ply_path").value
        profile_path = self.get_parameter("camera_profile").value
        if not ply_path_param or not profile_path:
            raise RuntimeError("Both 'ply_path' and 'camera_profile' parameters are required")

        # Accepts either a direct .ply, or a training model directory (resolved
        # via 'iterations') -- see gsplat2d_rendering.io.paths.resolve_ply_path.
        ply_path = resolve_ply_path(ply_path_param, iterations=self.get_parameter("iterations").value)

        self.profile = CameraProfile.from_yaml(profile_path)

        transform_path = self.get_parameter("gs_frame_transform").value
        self.gs_transform = (
            load_gs_frame_transform(transform_path) if transform_path
            else GSFrameTransform.identity()
        )

        lowpass = str(self.get_parameter("surfel_lowpass").value).lower()
        if lowpass not in ("auto", "true", "false"):
            raise RuntimeError(f"surfel_lowpass must be auto/true/false, got {lowpass!r}")
        self.get_logger().info(f"Loading Gaussian-splat model from {ply_path} ...")
        model = load_gaussian_model(
            ply_path,
            sh_degree=self.get_parameter("sh_degree").value,
            compression_level=self.get_parameter("compression_level").value,
            target_sh_degree=self.get_parameter("target_sh_degree").value,
            opacity_threshold=float(self.get_parameter("opacity_threshold").value),
            surfel_lowpass=None if lowpass == "auto" else lowpass == "true",
        )

        culling_enabled = bool(self.get_parameter("culling_enabled").value)
        octree = None
        if culling_enabled:
            octree = load_or_build_octree(
                ply_path,
                model.get_xyz.detach().cpu().numpy(),
                leaf_max=self.get_parameter("leaf_max").value,
                build_index=bool(self.get_parameter("build_index").value),
                opacity_threshold=float(self.get_parameter("opacity_threshold").value),
            )
            # Required precondition for SplatRenderer's contiguous-slice
            # gather (gsplat2d_rendering/render/rasterizer.py): without
            # this, leaf j's points wouldn't actually be at
            # model.xyz[node_offsets[j]:node_offsets[j+1]], and gather
            # would silently pull the wrong splats, not just be slow.
            # One-time cost at startup, not per-frame.
            perm = torch.from_numpy(octree.flat_indices).long().to(model.xyz.device)
            model.reorder_(perm)

        self._total_splats = model.num_points
        self._debug = bool(self.get_parameter("debug").value)
        # Separate from `debug`: the per-stage breakdown forces a
        # torch.cuda.synchronize() at each stage boundary, which costs real
        # milliseconds by design (it defeats the GPU pipeline overlap it's
        # trying to measure) -- keep it opt-in and off by default so a
        # release build never pays for it just because debug logging is on.
        self._enable_profiling = bool(self.get_parameter("enable_profiling").value)
        # Opens an OpenCV window showing exactly what this node just
        # rendered, bypassing ROS transport/RViz/rqt entirely -- a way to
        # rule those out as the source of a smoothness problem, see
        # debug_view.py.
        self._debug_view = bool(self.get_parameter("debug_view").value)
        self._debug_view_max_depth_m = float(self.get_parameter("debug_view_max_depth_m").value)

        publish_depth = bool(self.get_parameter("publish_depth").value)
        self._depth_encoding = str(self.get_parameter("depth_encoding").value) or self.profile.depth_encoding
        if self._depth_encoding not in DEPTH_ENCODINGS:
            raise RuntimeError(f"depth_encoding must be one of {DEPTH_ENCODINGS}, got {self._depth_encoding!r}")
        # Distortion is a warp after a pinhole render of a canvas covering
        # every ray the distorted camera sees (gs_sensor_core/render/distortion.py).
        self.lens = LensDistortion(self.profile)
        if not self.lens.is_identity:
            rp = self.lens.render_profile
            self.get_logger().info(
                f"{self.profile.distortion_model} lens: rendering a {rp.width}x{rp.height} pinhole "
                f"canvas (scale {self.lens.canvas_scale:.2f}) and warping it")
        seed = int(self.get_parameter("noise_seed").value)
        self.noise = SensorNoise(self.profile, seed=None if seed < 0 else seed)
        self._apply_noise = bool(self.get_parameter("sensor_noise").value) and self.noise.enabled
        self.rasterizer = CameraRasterizer(
            model, self.lens.render_profile,
            gs_scale=self.gs_transform.scale,
            publish_depth=publish_depth,
            octree=octree,
            culling_enabled=culling_enabled,
            max_sigma=float(self.get_parameter("max_sigma").value),
            near_crossing=bool(self.get_parameter("near_crossing").value),
            supersample=int(self.get_parameter("supersample").value),
        )

        # A dedicated group, distinct from the timer's default one, so a
        # MultiThreadedExecutor (see main()) can process an incoming pose
        # while a render is still running in the timer callback -- without
        # this, pose updates queue up behind the render and every frame
        # renders at a pose stale by up to one render duration.
        pose_callback_group = MutuallyExclusiveCallbackGroup()
        camera_frame = self.get_parameter("camera_frame").value or self.profile.frame_id
        self.pose_source = make_pose_source(
            self,
            kind=self.get_parameter("pose_source").value,
            ground_truth_topic=self.get_parameter("ground_truth_topic").value,
            world_frame=self.get_parameter("world_frame").value,
            camera_frame=camera_frame,
            callback_group=pose_callback_group,
        )

        self._image_pub = self.create_publisher(Image, "image_raw", 10)
        self._info_pub = self.create_publisher(CameraInfo, "camera_info", 10)
        self._depth_pub = (
            self.create_publisher(Image, "depth/image_raw", 10) if publish_depth else None
        )

        self._period_s = 1.0 / self.profile.update_rate
        self._first_pose_seen = False
        self._timer = self.create_timer(self._period_s, self._on_timer)

    def _on_timer(self) -> None:
        stamp = self.get_clock().now()
        pose_world = self.pose_source.get_pose(stamp)
        if pose_world is None:
            # Don't publish anything before the first successful pose lookup
            # -- avoids garbage frames while TF/bridge is still coming up.
            if not self._first_pose_seen:
                self.get_logger().info("Waiting for first pose ...", throttle_duration_sec=5.0)
            return
        self._first_pose_seen = True

        # Sampled right where pose_world is consumed, before any rendering
        # work -- this is the number that actually says whether the pose
        # used for this frame was fresh or stuck behind a prior render.
        pose_age_s = getattr(self.pose_source, "pose_age_s", lambda: None)()
        # The pose actually used to render may be older than `stamp` (e.g.
        # GroundTruthPoseSource ignores `stamp` and returns whatever was
        # last received) -- publish with the pose's own valid-at timestamp,
        # not the render loop's `now()`, so a downstream TF-based transform
        # resolves the exact same pose sample this render used. See
        # pose_source.py's `pose_stamp` docstring.
        publish_stamp = self.pose_source.pose_stamp() or stamp

        pose_gs = self.gs_transform.apply(pose_world)

        t0 = time.perf_counter()
        result = self.rasterizer.render(pose_gs, profile=self._enable_profiling)
        rgb, depth = self.lens.apply(result.rgb, result.depth)
        if self._apply_noise:
            rgb, depth = self.noise.apply(rgb, depth)
        elapsed_s = time.perf_counter() - t0

        if self._debug:
            # A dedicated flag rather than the ROS log-level mechanism --
            # --log-level debug also turns on rcl/rmw's own internal debug
            # noise, which drowns out the one line we actually want. Reused
            # to also gate per-stage profiling (extra torch.cuda.synchronize()
            # calls) so it's never paid on the normal hot path.
            msg = (
                f"Rendered {result.num_rendered:,} / {self._total_splats:,} splats "
                f"in {elapsed_s * 1000:.1f} ms"
            )
            if result.timings:
                breakdown = " ".join(f"{k}={v:.1f}ms" for k, v in result.timings.items())
                msg += f" [{breakdown}]"
            if pose_age_s is not None:
                msg += f" (pose age {pose_age_s * 1000:.1f} ms)"
            self.get_logger().info(msg, throttle_duration_sec=1.0)

        if elapsed_s > self._period_s:
            self.get_logger().warn(
                f"Render took {elapsed_s * 1000:.1f} ms, over the "
                f"{self._period_s * 1000:.1f} ms frame budget at "
                f"{self.profile.update_rate:.1f} Hz -- dropping frame timing",
                throttle_duration_sec=5.0,
            )
        if result.num_rendered == 0:
            self.get_logger().warn(
                "0 splats rendered this frame -- the camera pose is outside the model's "
                "content (or entirely culled). Check gs_frame_transform and the pose source, "
                "not the renderer itself.",
                throttle_duration_sec=5.0,
            )

        if self._debug_view:
            debug_view.show(rgb, depth, self._debug_view_max_depth_m)

        header = Header()
        header.stamp = publish_stamp.to_msg()
        header.frame_id = self.profile.frame_id

        self._image_pub.publish(rgb_to_image_msg(rgb, header))
        self._info_pub.publish(profile_to_camera_info(self.profile, header))
        if self._depth_pub is not None and depth is not None:
            self._depth_pub.publish(depth_to_image_msg(depth, header, self._depth_encoding))


def main(args=None):
    rclpy.init(args=args)
    node = CameraDebugNode()
    # 2 threads: the render timer and the pose subscription each get their
    # own callback group (see __init__) so one doesn't block the other --
    # rclpy.spin()'s default SingleThreadedExecutor would serialize them.
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        # ExternalShutdownException: rclpy's own SIGINT handler can
        # invalidate the context while executor.spin() is mid-wait,
        # raising this instead of (or in addition to) KeyboardInterrupt --
        # both are a normal Ctrl+C, not an error.
        pass
    finally:
        # Without this, the executor's worker thread pool is never told to
        # stop/join -- the process can hang around well after Ctrl+C
        # waiting for threads that were never signaled to exit. See
        # lidar_debug_node.py's main() for the same fix.
        executor.shutdown()
        debug_view.close()
        node.destroy_node()
        # rclpy's own SIGINT handler already calls rclpy.shutdown() on the
        # context before this finally block runs -- calling it again
        # unconditionally raises RCLError("rcl_shutdown already called"),
        # a harmless but noisy traceback on every Ctrl+C. rclpy.ok() is
        # False once that's already happened.
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
