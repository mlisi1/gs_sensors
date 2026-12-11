"""Spawn a robot carrying gs_cameras into a running GS world
(gz_world.launch.py), and bridge it to ROS 2. One include per robot.

The robot comes from a xacro (default urdf/gs_robot.urdf.xacro: diff drive,
front camera, optional rear camera); robot_state_publisher publishes its
TF with `robot_name/` as frame prefix. Under /<robot_name>:

  <camera>/image_raw, <camera>/depth/image_raw (16UC1 / 32FC1),
  <camera>/camera_info, <camera>/depth/camera_info   for each camera
  <lidar> (sensor_msgs/LaserScan)                     for each of `lidars`
  cmd_vel (in), odom (ground truth), joint_states, robot_description
  /tf: gs_world -> <robot_name>/odom -> <robot_name>/base_footprint -> ...
       -> <robot_name>/<camera>_optical_frame

  ros2 launch gs_sensors_ros gz_robot.launch.py robot_name:=robot1 \\
      front_profile:=config/camera_profiles/realsense_d435.yaml x:=1.0
A TurtleBot 4 (urdf/gs_turtlebot4.urdf.xacro) instead: robot_xacro:=<that>
cameras:=oakd_rgb_camera lidars:=scan front_profile:=.../oakd_pro.yaml.
A Clearpath Husky with D435s at ~0.88 m: robot_xacro:=urdf/gs_husky.urdf.xacro.
See README "Gazebo plugin".
"""
from __future__ import annotations

import os

import xacro
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from gs_sensors_ros.launch_utils import abs_path, gz_env

ARGS = [
    ("robot_name", "robot", "Model name, ROS namespace and TF frame prefix"),
    ("front_profile", "", "Front camera profile YAML (required with the default xacro)"),
    ("rear_profile", "", "Rear camera profile YAML; empty = no rear camera"),
    ("x", "0.0", "Spawn x (world frame, m)"),
    ("y", "0.0", "Spawn y"),
    ("z", "0.0", "Spawn z"),
    ("yaw", "0.0", "Spawn yaw (rad)"),
    ("timing", "auto", "gs_camera <timing>: auto, sync or async"),
    ("supersample", "2", "gs_camera <supersample>"),
    ("sensor_noise", "true", "gs_camera <sensor_noise>"),
    ("debug", "false", "gs_camera <debug> (log shows with gz_world verbose:=true)"),
    ("overlay", "false", "gs_camera <overlay>: other robots and spawned objects appear "
                         "in the images (Gazebo renders them, merged by depth)"),
    ("robot_xacro", "", "Your own robot xacro; empty = urdf/gs_robot.urdf.xacro. It gets "
                        "every argument above as a xacro arg"),
    ("cameras", "", "gs_camera sensor names to bridge, space-separated; empty = "
                    "front_camera (+ rear_camera with rear_profile)"),
    ("lidars", "", "gz lidar topics under /<robot_name> to bridge as LaserScan, "
                   "space-separated (e.g. scan); empty = none"),
    ("world_frame", "gs_world", "Publish world_frame -> <robot_name>/odom (identity: odom is "
                                "ground truth), one TF root for all robots; empty = don't"),
]


def _setup(context):
    arg = {name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGS}
    robot = arg["robot_name"].strip("/")
    xacro_file = arg["robot_xacro"] or os.path.join(
        FindPackageShare("gs_sensors_ros").perform(context), "urdf", "gs_robot.urdf.xacro")
    if not arg["robot_xacro"] and not arg["front_profile"]:
        raise RuntimeError("gz_robot.launch.py: 'front_profile' is required")
    mappings = dict(arg, robot_name=robot, front_profile=abs_path(arg["front_profile"]),
                    rear_profile=abs_path(arg["rear_profile"]))
    description = xacro.process_file(xacro_file, mappings=mappings).toxml()
    cameras = arg["cameras"].split() or (
        ["front_camera"] + (["rear_camera"] if arg["rear_profile"] else []))

    ns = f"/{robot}"
    sim_time = {"use_sim_time": True}
    bridge_args = [
        f"{ns}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
        f"{ns}/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        f"{ns}/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        f"{ns}/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
    ]
    remaps = [(f"{ns}/tf", "/tf")]
    actions = []
    for cam in cameras:
        c = f"{ns}/{cam}"
        bridge_args += [f"{c}/image@sensor_msgs/msg/Image[gz.msgs.Image",
                        f"{c}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
                        f"{c}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo"]
        remaps += [(f"{c}/image", f"{c}/image_raw"), (f"{c}/depth_image", f"{c}/depth/image_gz")]
        # mono16 (what the bridge makes of 16-bit depth) -> 16UC1, and
        # camera_info -> depth/camera_info.
        actions.append(Node(package="gs_sensors_ros", executable="depth_relabel", namespace=c,
                            name="depth_relabel", output="screen", parameters=[sim_time]))
    for lidar in arg["lidars"].split():
        bridge_args.append(f"{ns}/{lidar}@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan")
    if arg["world_frame"]:
        # odom is ground truth (OdometryPublisher: world pose), so it *is*
        # the world frame; this joins every robot's tree under one root.
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="world_to_odom",
            namespace=ns, output="screen", parameters=[sim_time],
            arguments=["--frame-id", arg["world_frame"], "--child-frame-id", f"{robot}/odom"]))
    return actions + [
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace=ns,
             output="screen",
             parameters=[sim_time, {"robot_description": description, "frame_prefix": f"{robot}/"}]),
        Node(package="ros_gz_sim", executable="create", output="screen", additional_env=gz_env(),
             arguments=["-name", robot, "-topic", f"{ns}/robot_description",
                        "-x", arg["x"], "-y", arg["y"], "-z", arg["z"], "-Y", arg["yaw"]]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="gs_robot_bridge",
             namespace=ns, output="screen", parameters=[sim_time], arguments=bridge_args,
             remappings=remaps, additional_env=gz_env()),
    ]


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc)
         for name, default, doc in ARGS]
        + [OpaqueFunction(function=_setup)])
