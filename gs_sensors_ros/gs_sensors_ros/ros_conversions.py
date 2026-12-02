"""tensor/numpy render outputs -> sensor_msgs/Image + CameraInfo + PointCloud2.

No rendering or frame-transform decisions belong here -- only message
construction from already-rendered arrays and an already-loaded profile.
"""
from __future__ import annotations

import numpy as np
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from gs_sensor_core.camera_profiles.schema import CameraProfile

_POINTCLOUD_FIELDS = [
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
]


def points_to_pointcloud2_msg(xyz: np.ndarray, intensity: np.ndarray, header: Header) -> PointCloud2:
    """`xyz`: `[K, 3]` float32, metric meters, in the LiDAR's own frame (see
    `render/lidar/pointcloud.py` -- points are NOT re-transformed by pose
    here, same as a real spinning-LiDAR driver: `header.frame_id` names the
    sensor frame, and TF is what places these in world/map for a consumer
    that needs it). `intensity`: `[K]` float32."""
    structured = np.zeros(xyz.shape[0], dtype=[
        ("x", np.float32), ("y", np.float32), ("z", np.float32), ("intensity", np.float32),
    ])
    structured["x"], structured["y"], structured["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    structured["intensity"] = intensity
    return point_cloud2.create_cloud(header, _POINTCLOUD_FIELDS, structured)


def rgb_to_image_msg(rgb: np.ndarray, header: Header) -> Image:
    msg = Image()
    msg.header = header
    msg.height, msg.width = rgb.shape[:2]
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(rgb).tobytes()
    return msg


DEPTH_ENCODINGS = ("32FC1", "16UC1")


def depth_to_image_msg(depth: np.ndarray, header: Header, encoding: str = "32FC1") -> Image:
    """`depth` in meters, 0 = no measurement. "32FC1": float meters.
    "16UC1": integer millimetres, what the RealSense ROS driver publishes;
    0 stays 0, and depth beyond 65.535 m (not representable) becomes 0."""
    msg = Image()
    msg.header = header
    msg.height, msg.width = depth.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    if encoding == "16UC1":
        mm = np.rint(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0)
        mm[(mm < 0) | (mm > 65535)] = 0
        msg.step = msg.width * 2
        msg.data = np.ascontiguousarray(mm, dtype=np.uint16).tobytes()
    elif encoding == "32FC1":
        msg.step = msg.width * 4
        msg.data = np.ascontiguousarray(depth, dtype=np.float32).tobytes()
    else:
        raise ValueError(f"depth encoding must be one of {DEPTH_ENCODINGS}, got {encoding!r}")
    return msg


def profile_to_camera_info(profile: CameraProfile, header: Header) -> CameraInfo:
    msg = CameraInfo()
    msg.header = header
    msg.width = profile.width
    msg.height = profile.height
    msg.distortion_model = profile.distortion_model
    msg.d = list(profile.distortion_coeffs)
    msg.k = [profile.fx, 0.0, profile.cx,
             0.0, profile.fy, profile.cy,
             0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0]
    msg.p = [profile.fx, 0.0, profile.cx, 0.0,
             0.0, profile.fy, profile.cy, 0.0,
             0.0, 0.0, 1.0, 0.0]
    return msg
