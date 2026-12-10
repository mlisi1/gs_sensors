"""One-command demo of the phase-2 Gazebo plugin: a GS world
(gz_world.launch.py) with one example robot (gz_robot.launch.py) carrying a
front gs_camera, and a rear one with rear_profile.

  ros2 launch gs_sensors_ros gz_camera.launch.py \\
      model:=test_data/Crosslab_full \\
      camera_profile:=config/camera_profiles/realsense_d435.yaml \\
      gs_frame_transform:=config/gs_frame_transforms/crosslab_full.json
  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/robot/cmd_vel

Topics: /robot/front_camera/{image_raw, depth/image_raw, camera_info,
depth/camera_info}, /robot/odom, /tf (root gs_world), /clock. See README "Gazebo plugin".
"""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

ARGS = [
    ("model", "", "Trained model: a .ply or a training output directory (or world_file)"),
    ("world_file", "", "Ready-made world SDF instead of the template (gz_world.launch.py)"),
    ("camera_profile", "", "Front camera profile YAML (required)"),
    ("rear_profile", "", "Rear camera profile YAML; empty = no rear camera"),
    ("gs_frame_transform", "", "World -> model training frame JSON; empty = identity"),
    ("scene_options", "", "Model-loading options, 'name=value ...'"),
    ("robot_name", "robot", "Robot model name, ROS namespace and TF frame prefix"),
    ("x", "0.0", "Spawn x"), ("y", "0.0", "Spawn y"), ("yaw", "0.0", "Spawn yaw"),
    ("timing", "auto", "gs_camera <timing>"),
    ("supersample", "2", "gs_camera <supersample>"),
    ("sensor_noise", "true", "gs_camera <sensor_noise>"),
    ("debug", "false", "gs_camera <debug>, and gz-sim -v 3 so its log shows"),
    ("overlay", "false", "gs_camera <overlay>: robots/spawned objects in the images"),
    ("real_time_factor", "1.0", "World RTF cap; 0 = as fast as possible"),
    ("gui", "false", "Gazebo GUI (shows the floor and robot, not the splats)"),
]


def generate_launch_description():
    a = {name: LaunchConfiguration(name) for name, _, _ in ARGS}
    share = FindPackageShare("gs_sensors_ros")

    def include(name, args):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([share, "launch", name])),
            launch_arguments=args.items())

    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc)
         for name, default, doc in ARGS]
        + [include("gz_world.launch.py", {
               "model": a["model"], "world_file": a["world_file"],
               "gs_frame_transform": a["gs_frame_transform"],
               "scene_options": a["scene_options"], "real_time_factor": a["real_time_factor"],
               "gui": a["gui"], "verbose": a["debug"]}),
           include("gz_robot.launch.py", {
               "robot_name": a["robot_name"], "front_profile": a["camera_profile"],
               "rear_profile": a["rear_profile"], "x": a["x"], "y": a["y"], "yaw": a["yaw"],
               "timing": a["timing"], "supersample": a["supersample"],
               "sensor_noise": a["sensor_noise"], "debug": a["debug"],
               "overlay": a["overlay"]})])
