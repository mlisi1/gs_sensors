"""A Gazebo world rendered by a Gaussian-splat model (phase 2): fills a world
template (default worlds/gs_world.sdf.in: a floor + the GsCameraSystem
plugin loading `model`), starts gz-sim with it and bridges /clock. Then
spawn robots carrying gs_cameras with gz_robot.launch.py (one per robot).

  ros2 launch gs_sensors_ros gz_world.launch.py \\
      model:=test_data/Crosslab_full \\
      gs_frame_transform:=config/gs_frame_transforms/crosslab_full.json
  ros2 launch gs_sensors_ros gz_world.launch.py world_file:=/path/to/world.sdf
See README "Gazebo plugin".
"""
from __future__ import annotations

import os
import tempfile

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from gs_sensors_ros.launch_utils import abs_path, gui_env, gz_env, option_elements

ARGS = [
    ("model", "", "Trained model: a .ply or a training output directory (required)"),
    ("gs_frame_transform", "", "World -> model training frame JSON; empty = identity"),
    ("scene_options", "", "Model-loading options, 'name=value ...' "
                          "(e.g. 'opacity_threshold=0.05'; README)"),
    ("world_template", "", "World template; empty = worlds/gs_world.sdf.in"),
    ("world_file", "", "A ready-made world SDF, started as is (its GsCameraSystem block names "
                       "the model); replaces the template, so model, gs_frame_transform, "
                       "scene_options, world_template and real_time_factor must stay unset"),
    ("world_name", "gs_world", "Only used for the generated file's name"),
    ("real_time_factor", "1.0", "World RTF cap; 0 = as fast as possible"),
    ("gui", "false", "Start the Gazebo GUI (it shows the floor and robots, not the splats)"),
    ("verbose", "false", "gz-sim -v 3: shows the plugin's load and timing messages"),
]


def _setup(context):
    arg = {name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGS}
    if arg["world_file"]:
        world_path = _check_world_file(arg)
    else:
        world_path = _fill_world_template(arg, context)

    # --headless-rendering: overlay cameras (Ogre2) render via EGL, no display.
    gui = arg["gui"].lower() == "true"
    cmd = (["gz", "sim", "-r"] + ([] if gui else ["-s", "--headless-rendering"])
           + (["-v", "3"] if arg["verbose"].lower() == "true" else []) + [world_path])
    env = gz_env()
    return [
        ExecuteProcess(cmd=cmd, output="screen", on_exit=Shutdown(),
                       additional_env={**env, **(gui_env() if gui else {})}),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="gs_clock_bridge",
             output="screen", parameters=[{"use_sim_time": True}], additional_env=env,
             arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]),
    ]


_TEMPLATE_ONLY = ("model", "gs_frame_transform", "scene_options", "world_template")


def _check_world_file(arg) -> str:
    """The world as is. Its own <plugin> paths resolve against gz-sim's cwd
    (launch cwd) and GZ_SIM_RESOURCE_PATH, not its directory: gz-sim 8
    gives world plugins no file path, so write them absolute."""
    given = [name for name in _TEMPLATE_ONLY if arg[name]]
    if arg["real_time_factor"] != "1.0":
        given.append("real_time_factor")
    if given:
        raise RuntimeError("gz_world.launch.py: world_file is started as is, set these in it "
                           f"instead (they only fill the template): {', '.join(given)}")
    path = abs_path(arg["world_file"])
    if not os.path.isfile(path):
        raise RuntimeError(f"gz_world.launch.py: world_file not found: {path}")
    return path


def _fill_world_template(arg, context) -> str:
    if not arg["model"]:
        raise RuntimeError("gz_world.launch.py: 'model' (or 'world_file') is required")
    transform = abs_path(arg["gs_frame_transform"])
    template = arg["world_template"] or os.path.join(
        FindPackageShare("gs_sensors_ros").perform(context), "worlds", "gs_world.sdf.in")
    with open(template) as f:
        world = f.read()
    fields = {
        "@MODEL@": abs_path(arg["model"]),
        "@GS_FRAME_TRANSFORM_ELEMENT@":
            f"<gs_frame_transform>{transform}</gs_frame_transform>" if transform else "",
        "@SCENE_OPTIONS_ELEMENTS@": option_elements(arg["scene_options"]),
        "@REAL_TIME_FACTOR@": arg["real_time_factor"],
    }
    for key, value in fields.items():
        world = world.replace(key, value)
    world_path = os.path.join(tempfile.gettempdir(), f"gs_sensors_{arg['world_name']}.sdf")
    with open(world_path, "w") as f:
        f.write(world)
    return world_path


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc)
         for name, default, doc in ARGS]
        + [OpaqueFunction(function=_setup)])
