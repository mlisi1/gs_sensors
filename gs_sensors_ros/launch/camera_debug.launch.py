"""Launches one gs_sensors_ros camera_debug_node instance.

One node instance = one simulated camera. For a multi-camera rig, include
this launch file multiple times (e.g. from a parent launch file) with
different `camera_name` / `camera_profile` / `gs_frame_transform` values --
`camera_name` becomes the node's namespace so topics don't collide.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("camera_name", default_value="camera",
                              description="Namespace for this camera instance"),
        DeclareLaunchArgument("ply_path", description="Path to a .ply, or a training model directory"),
        DeclareLaunchArgument("iterations", default_value="30000",
                              description="Used only when ply_path is a training model directory"),
        DeclareLaunchArgument("camera_profile", description="Path to a camera_profiles/*.yaml"),
        DeclareLaunchArgument("gs_frame_transform", default_value="",
                              description="Path to a gs_T_world transform JSON (empty = identity)"),
        DeclareLaunchArgument("sh_degree", default_value="-1"),
        DeclareLaunchArgument("compression_level", default_value="0",
                              description="0 (none) - 3 (aggressive); see gsplat2d_rendering.compression"),
        DeclareLaunchArgument("target_sh_degree", default_value="1",
                              description="Only used at compression_level 2"),
        DeclareLaunchArgument("opacity_threshold", default_value="0.0",
                              description="Permanently drops splats at/under this activated "
                                          "opacity when the model loads (0.0 = off, no pruning). "
                                          "Kestrel's own default is 0.05 -- on this project's real "
                                          "test model that removes ~67% of all splats (median "
                                          "opacity across the whole model is ~0.004), so this is "
                                          "not a marginal cut. Off by default pending visual "
                                          "verification -- see gsplat2d_rendering.compression's "
                                          "prune_low_opacity"),
        DeclareLaunchArgument("surfel_lowpass", default_value="auto",
                              description="auto/true/false: render with the 2DGS screen-space "
                                          "low-pass. Must match how the model was trained; 'auto' "
                                          "reads the PLY's 'comment surfel_lowpass' header, else on"),
        DeclareLaunchArgument("max_sigma", default_value="0.0",
                              description="Truncate splats at this many std devs instead of their "
                                          "exact alpha_min contour (0 = off). Faster, slightly "
                                          "different image"),
        DeclareLaunchArgument("near_crossing", default_value="false",
                              description="Draw the in-front part of discs crossing the near plane "
                                          "(off = cull them, as the old kernel did)"),
        DeclareLaunchArgument("supersample", default_value="2",
                              description="Render k x k sub-samples per pixel and box-average RGB "
                                          "(anti-shimmer; 1 = off). Depth = nearest sub-sample hit"),
        DeclareLaunchArgument("depth_encoding", default_value="",
                              description="32FC1 (float meters) or 16UC1 (integer mm); empty = "
                                          "the camera profile's depth_encoding"),
        DeclareLaunchArgument("sensor_noise", default_value="true",
                              description="Apply the camera profile's depth_noise / rgb_noise "
                                          "sections (false = noise-free images)"),
        DeclareLaunchArgument("noise_seed", default_value="-1",
                              description="Noise random seed; -1 = different every run"),
        DeclareLaunchArgument("culling_enabled", default_value="true",
                              description="Octree frustum culling (GPU-native)"),
        DeclareLaunchArgument("build_index", default_value="false",
                              description="Build the octree index if no cached one exists yet"),
        DeclareLaunchArgument("leaf_max", default_value="5000",
                              description="Max splats per octree leaf node"),
        DeclareLaunchArgument("publish_depth", default_value="true"),
        DeclareLaunchArgument("pose_source", default_value="ground_truth",
                              description="'ground_truth' or 'tf'"),
        DeclareLaunchArgument("ground_truth_topic", default_value="pose"),
        DeclareLaunchArgument("world_frame", default_value="world"),
        DeclareLaunchArgument("camera_frame", default_value="",
                              description="Defaults to the profile's frame_id if empty"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("debug", default_value="false",
                              description="Print rendered/total splat count + timing once per second"),
        DeclareLaunchArgument("enable_profiling", default_value="false",
                              description="Per-stage render timing breakdown in the debug log "
                                          "(cull/gather/sh_eval/rasterize/depth_extract/copy_to_cpu). "
                                          "Costs real ms (forces a torch.cuda.synchronize() per stage) "
                                          "-- separate from 'debug' so it's off by default; only takes "
                                          "effect when debug:=true is also set, since that's what logs it"),
        DeclareLaunchArgument("debug_view", default_value="false",
                              description="Opens an OpenCV window showing exactly what this node "
                                          "rendered (RGB | depth side by side), bypassing ROS "
                                          "transport/RViz/rqt entirely -- use to rule those out as "
                                          "the source of a smoothness problem. See "
                                          "gs_sensors_ros/debug_view.py"),
        DeclareLaunchArgument("debug_view_max_depth_m", default_value="10.0",
                              description="Depth normalization range for debug_view's colorized "
                                          "depth panel only -- doesn't affect published depth"),
    ]

    node = Node(
        package="gs_sensors_ros",
        executable="camera_debug_node",
        name="camera_debug_node",
        namespace=LaunchConfiguration("camera_name"),
        output="screen",
        parameters=[{
            "ply_path": LaunchConfiguration("ply_path"),
            "iterations": ParameterValue(LaunchConfiguration("iterations"), value_type=int),
            "camera_profile": LaunchConfiguration("camera_profile"),
            "gs_frame_transform": LaunchConfiguration("gs_frame_transform"),
            "sh_degree": ParameterValue(LaunchConfiguration("sh_degree"), value_type=int),
            "compression_level": ParameterValue(LaunchConfiguration("compression_level"), value_type=int),
            "target_sh_degree": ParameterValue(LaunchConfiguration("target_sh_degree"), value_type=int),
            "opacity_threshold": ParameterValue(LaunchConfiguration("opacity_threshold"), value_type=float),
            "surfel_lowpass": LaunchConfiguration("surfel_lowpass"),
            "max_sigma": ParameterValue(LaunchConfiguration("max_sigma"), value_type=float),
            "near_crossing": ParameterValue(LaunchConfiguration("near_crossing"), value_type=bool),
            "supersample": ParameterValue(LaunchConfiguration("supersample"), value_type=int),
            "sensor_noise": ParameterValue(LaunchConfiguration("sensor_noise"), value_type=bool),
            "depth_encoding": LaunchConfiguration("depth_encoding"),
            "noise_seed": ParameterValue(LaunchConfiguration("noise_seed"), value_type=int),
            "culling_enabled": ParameterValue(LaunchConfiguration("culling_enabled"), value_type=bool),
            "build_index": ParameterValue(LaunchConfiguration("build_index"), value_type=bool),
            "leaf_max": ParameterValue(LaunchConfiguration("leaf_max"), value_type=int),
            "publish_depth": ParameterValue(LaunchConfiguration("publish_depth"), value_type=bool),
            "pose_source": LaunchConfiguration("pose_source"),
            "ground_truth_topic": LaunchConfiguration("ground_truth_topic"),
            "world_frame": LaunchConfiguration("world_frame"),
            "camera_frame": LaunchConfiguration("camera_frame"),
            "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
            "debug": ParameterValue(LaunchConfiguration("debug"), value_type=bool),
            "enable_profiling": ParameterValue(LaunchConfiguration("enable_profiling"), value_type=bool),
            "debug_view": ParameterValue(LaunchConfiguration("debug_view"), value_type=bool),
            "debug_view_max_depth_m": ParameterValue(LaunchConfiguration("debug_view_max_depth_m"), value_type=float),
        }],
    )

    return LaunchDescription(args + [node])
