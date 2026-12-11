"""Nav2 (mapless) + RViz on a robot of a running GS world
(gz_camera.launch.py, or gz_world + gz_robot): goals from RViz's "2D Goal
Pose", obstacles only from the rendered depth camera.

  ros2 launch gs_sensors_ros gz_nav2.launch.py [robot_name:=robot] [rviz:=false]

Needs Nav2 (controller, planner, behaviors, bt_navigator, lifecycle_manager,
DWB, NavFn), depth_image_proc, image_proc and rviz2; not package
dependencies, install them for this example. Odom is ground truth, the
costmaps roll in world_frame. Nav2's costmaps get the depth image decimated
(<camera>/points_nav): full 640x480 clouds make the publisher drop from 30
to 2-5 Hz once Nav2 or RViz subscribes. The colored cloud
(<camera>/points, cloud:=true) is for RViz only, 2x2-decimated by default.
RViz's RGB/depth panels start disabled: on, they slow the camera to ~21 Hz.
One robot per launch (Nav2's nodes and topics are not namespaced). See README "Nav2 example".
"""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from gs_sensors_ros.launch_utils import abs_path, fill_template

ARGS = [
    ("robot_name", "robot", "Robot (namespace / TF prefix) to navigate"),
    ("camera", "front_camera", "Its gs_camera whose depth feeds the costmaps"),
    ("world_frame", "gs_world", "Global frame of the costmaps (gz_robot's world_frame)"),
    ("decimation", "4", "Depth decimation for Nav2's cloud, both axes"),
    ("cloud", "true", "Colored cloud <camera>/points for RViz"),
    ("cloud_decimation", "2", "Its decimation, both axes; 1 = full resolution (5 Hz in RViz)"),
    ("robot_radius", "0.3", "Costmap robot radius (m), used when footprint is empty; "
                            "0.3 = the example robot, 0.18 = TurtleBot 4"),
    ("footprint", "", "Costmap footprint polygon in base_footprint, e.g. Husky: "
                      "[[0.494,0.335],[0.494,-0.335],[-0.494,-0.335],[-0.494,0.335]]; "
                      "empty = the robot_radius circle"),
    ("rviz", "true", "Start RViz"),
    ("params_template", "", "Nav2 params template (@ROBOT@, @CAMERA@, @WORLD_FRAME@, "
                            "@ROBOT_RADIUS@, @FOOTPRINT@); "
                            "empty = config/nav2/nav2_params.yaml.in"),
    ("rviz_template", "", "RViz config template; empty = config/nav2/nav2.rviz.in"),
]
SERVERS = [("nav2_controller", "controller_server"), ("nav2_planner", "planner_server"),
           ("nav2_behaviors", "behavior_server"), ("nav2_bt_navigator", "bt_navigator")]


def _setup(context):
    arg = {name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGS}
    robot = arg["robot_name"].strip("/")
    share = FindPackageShare("gs_sensors_ros").perform(context)
    fields = {"ROBOT": robot, "CAMERA": arg["camera"], "WORLD_FRAME": arg["world_frame"],
              "ROBOT_RADIUS": arg["robot_radius"], "FOOTPRINT": arg["footprint"].strip() or "[]"}
    params = fill_template(abs_path(arg["params_template"]) or f"{share}/config/nav2/nav2_params.yaml.in",
                           fields, f"gs_sensors_nav2_{robot}.yaml")
    rviz = fill_template(abs_path(arg["rviz_template"]) or f"{share}/config/nav2/nav2.rviz.in",
                         fields, f"gs_sensors_nav2_{robot}.rviz")
    c = f"/{robot}/{arg['camera']}"
    sim = {"use_sim_time": True}
    d = int(arg["decimation"])
    actions = [
        _decimate("nav_decimate", c, "depth/image_raw", "depth/camera_info", "depth_nav", d, sim),
        Node(package="depth_image_proc", executable="point_cloud_xyz_node", name="nav_cloud",
             parameters=[sim],
             remappings=[("image_rect", f"{c}/depth_nav/image_raw"),
                         ("camera_info", f"{c}/depth_nav/camera_info"),
                         ("points", f"{c}/points_nav")]),
        *[Node(package=p, executable=e, name=e, output="screen", parameters=[params],
               remappings=[("cmd_vel", f"/{robot}/cmd_vel")]) for p, e in SERVERS],
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager", output="screen",
             parameters=[sim, {"autostart": True, "node_names": [e for _, e in SERVERS]}]),
    ]
    if arg["cloud"].lower() == "true":
        actions += _rviz_cloud(c, int(arg["cloud_decimation"]), sim)
    if arg["rviz"].lower() == "true":
        # With use_sim_time and /clock gone (the world stopped first), RViz
        # ignores SIGINT; it ends on SIGTERM, so don't wait the default 5 s.
        actions.append(Node(package="rviz2", executable="rviz2", arguments=["-d", rviz],
                            parameters=[sim], sigterm_timeout="1"))
    return actions


def _decimate(name, c, image_in, info_in, out, d, sim):
    return Node(package="image_proc", executable="crop_decimate_node", name=name,
                parameters=[sim, {"decimation_x": d, "decimation_y": d}],
                remappings=[("in/image_raw", f"{c}/{image_in}"), ("in/camera_info", f"{c}/{info_in}"),
                            ("out/image_raw", f"{c}/{out}/image_raw"),
                            ("out/camera_info", f"{c}/{out}/camera_info")])


def _rviz_cloud(c, d, sim):
    """<camera>/points from RGB + depth, both decimated by d if d > 1."""
    rgb, rgb_info, depth = "image_raw", "camera_info", "depth/image_raw"
    actions = []
    if d > 1:
        actions = [_decimate("rviz_decimate_rgb", c, rgb, rgb_info, "rgb_rviz", d, sim),
                   _decimate("rviz_decimate_depth", c, depth, "depth/camera_info", "depth_rviz", d, sim)]
        rgb, rgb_info, depth = "rgb_rviz/image_raw", "rgb_rviz/camera_info", "depth_rviz/image_raw"
    return actions + [Node(
        package="depth_image_proc", executable="point_cloud_xyzrgb_node", name="rviz_cloud",
        parameters=[sim, {"exact_sync": True}],  # RGB and depth share stamps
        remappings=[("rgb/image_rect_color", f"{c}/{rgb}"), ("rgb/camera_info", f"{c}/{rgb_info}"),
                    ("depth_registered/image_rect", f"{c}/{depth}"), ("points", f"{c}/points")])]


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=doc)
         for name, default, doc in ARGS]
        + [OpaqueFunction(function=_setup)])
