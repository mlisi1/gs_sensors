"""Gazebo + gs_camera plugin + ROS 2 bridge: a robot in a world whose camera
images come from a trained Gaussian-splat model (phase 2).

Fills a world template (default worlds/gs_robot.sdf.in: a diff-drive robot
with a gs_camera on a mast) with the model/profile/transform given here,
starts gz-sim with it, and bridges the camera to ROS with the same topic
names as the phase-1 camera node:

  /<camera_name>/image_raw          sensor_msgs/Image (rgb8)
  /<camera_name>/depth/image_raw    sensor_msgs/Image (16UC1 or 32FC1)
  /<camera_name>/camera_info        sensor_msgs/CameraInfo
  /<camera_name>/depth/camera_info  the same, next to the depth image
  /tf                               gs_world -> robot -> robot/chassis ->
                                    robot/chassis/camera -> <profile frame_id>
  /clock, /cmd_vel (to the robot), /odom

Example:
  ros2 launch gs_sensors_ros gz_camera.launch.py \\
      model:=test_data/Crosslab_full \\
      camera_profile:=config/camera_profiles/realsense_d435.yaml \\
      gs_frame_transform:=config/gs_frame_transforms/crosslab_full.json
See README "Gazebo plugin".
"""
from __future__ import annotations

import math
import os
import tempfile

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# Names fixed by worlds/gs_robot.sdf.in (a custom template must keep them).
_GZ_CAMERA_TOPIC = "/gs_camera"
_ROBOT = "robot"
_SENSOR_FRAME = "robot/chassis/camera"

_ARGS = [
    ("model", "", "Trained model: a .ply or a training output directory (required)"),
    ("camera_profile", "", "Camera profile YAML (required)"),
    ("gs_frame_transform", "", "World -> model training frame JSON; empty = identity"),
    ("camera_name", "camera", "ROS namespace of the camera topics"),
    ("world_template", "", "World template; empty = worlds/gs_robot.sdf.in"),
    ("robot_pose", "0 0 0 0 0 0", "Initial robot pose in the world, 'x y z roll pitch yaw'"),
    ("timing", "auto", "gs_camera <timing>: auto, sync or async"),
    ("supersample", "2", "gs_camera <supersample>"),
    ("sensor_noise", "true", "gs_camera <sensor_noise>"),
    ("debug", "false", "gs_camera <debug>: timing log + optical_pose topic (and gz-sim -v 3)"),
    ("options", "", "More <gz:gs_camera> render options, 'name=value ...' "
                    "(e.g. 'opacity_threshold=0.05 culling_enabled=false'; README); "
                    "these win over supersample / sensor_noise"),
    ("real_time_factor", "1.0", "World real_time_factor; 0 = as fast as possible"),
    ("gui", "false", "Start the Gazebo GUI (it shows the floor and robot, not the splats)"),
]


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path)) if path else ""


def _option_elements(arg: dict) -> str:
    """supersample, sensor_noise and 'a=1 b=x' options -> render option
    elements, later ones winning. The plugin validates names and values."""
    options = {"supersample": arg["supersample"], "sensor_noise": arg["sensor_noise"]}
    for pair in arg["options"].split():
        name, sep, value = pair.partition("=")
        if not sep or not name.isidentifier():
            raise RuntimeError(f"gz_camera.launch.py: options: expected name=value, got '{pair}'")
        options[name] = value
    return "".join(f"<{name}>{value}</{name}>" for name, value in options.items())


def _setup(context):
    arg = {name: LaunchConfiguration(name).perform(context) for name, _, _ in _ARGS}
    for required in ("model", "camera_profile"):
        if not arg[required]:
            raise RuntimeError(f"gz_camera.launch.py: '{required}' is required")
    model, profile, transform = _abs(arg["model"]), _abs(arg["camera_profile"]), _abs(arg["gs_frame_transform"])
    with open(profile) as f:
        optical_frame = yaml.safe_load(f)["frame_id"]

    template = arg["world_template"] or os.path.join(
        FindPackageShare("gs_sensors_ros").perform(context), "worlds", "gs_robot.sdf.in")
    with open(template) as f:
        world = f.read()
    fields = {
        "@MODEL@": model,
        "@PROFILE@": profile,
        "@GS_FRAME_TRANSFORM_ELEMENT@":
            f"<gs_frame_transform>{transform}</gs_frame_transform>" if transform else "",
        "@TIMING@": arg["timing"],
        "@DEBUG@": arg["debug"],
        "@OPTIONS_ELEMENTS@": _option_elements(arg),
        "@REAL_TIME_FACTOR@": arg["real_time_factor"],
        "@ROBOT_POSE@": arg["robot_pose"],
    }
    for key, value in fields.items():
        world = world.replace(key, value)
    world_path = os.path.join(tempfile.gettempdir(), f"gs_sensors_{arg['camera_name']}_world.sdf")
    with open(world_path, "w") as f:
        f.write(world)

    ns = "/" + arg["camera_name"].strip("/")
    gz_cmd = (["gz", "sim", "-r"] + ([] if arg["gui"].lower() == "true" else ["-s"])
              # the plugin's load/timing messages are gzmsg (level 3)
              + (["-v", "3"] if arg["debug"].lower() == "true" else []) + [world_path])
    sim_time = {"use_sim_time": True}
    return [
        ExecuteProcess(cmd=gz_cmd, output="screen", on_exit=Shutdown()),
        Node(
            package="ros_gz_bridge", executable="parameter_bridge", name="gs_camera_bridge",
            output="screen", parameters=[sim_time],
            arguments=[
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                f"{_GZ_CAMERA_TOPIC}/image@sensor_msgs/msg/Image[gz.msgs.Image",
                f"{_GZ_CAMERA_TOPIC}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
                f"{_GZ_CAMERA_TOPIC}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                f"/model/{_ROBOT}/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
                f"/model/{_ROBOT}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                f"/model/{_ROBOT}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            ],
            remappings=[
                (f"{_GZ_CAMERA_TOPIC}/image", f"{ns}/image_raw"),
                (f"{_GZ_CAMERA_TOPIC}/depth_image", f"{ns}/depth/image_gz"),
                (f"{_GZ_CAMERA_TOPIC}/camera_info", f"{ns}/camera_info"),
                (f"/model/{_ROBOT}/pose", "/tf"),
                (f"/model/{_ROBOT}/cmd_vel", "/cmd_vel"),
                (f"/model/{_ROBOT}/odometry", "/odom"),
            ],
        ),
        # mono16 (what the bridge makes of 16-bit depth) -> 16UC1, and
        # camera_info -> depth/camera_info.
        Node(package="gs_sensors_ros", executable="depth_relabel", namespace=ns,
             output="screen", parameters=[sim_time]),
        # Gazebo sensor frame (x forward, z up) -> optical frame (z forward,
        # x right, y down): the same rotation the plugin applies.
        Node(
            package="tf2_ros", executable="static_transform_publisher", name="gs_camera_optical_tf",
            output="screen", parameters=[sim_time],
            arguments=["--roll", str(-math.pi / 2), "--pitch", "0", "--yaw", str(-math.pi / 2),
                       "--frame-id", _SENSOR_FRAME, "--child-frame-id", optical_frame],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc)
         for name, default, doc in _ARGS]
        + [OpaqueFunction(function=_setup)])
