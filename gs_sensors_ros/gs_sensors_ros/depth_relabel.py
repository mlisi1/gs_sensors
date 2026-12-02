"""Depth glue for the Gazebo plugin's bridged camera, so it looks like the
phase-1 node / a RealSense driver to ROS consumers:

- `depth/image_gz` -> `depth/image_raw`, relabelling `mono16` as `16UC1`.
  ros_gz_bridge maps gz.msgs.Image's L_INT16 to `mono16`: same bytes
  (uint16 millimetres), different encoding string. Other encodings pass
  through unchanged.
- `camera_info` -> `depth/camera_info`. image_transport consumers
  (depth_image_proc) look for the camera_info next to the image topic; the
  depth is rendered by the same camera, so it is the same message.
"""
from __future__ import annotations

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


class DepthRelabel(Node):

    def __init__(self):
        super().__init__("depth_relabel")
        self._pub = self.create_publisher(Image, "depth/image_raw", 10)
        self._info_pub = self.create_publisher(CameraInfo, "depth/camera_info", 10)
        self.create_subscription(Image, "depth/image_gz", self._on_image, 10)
        self.create_subscription(CameraInfo, "camera_info", self._info_pub.publish, 10)

    def _on_image(self, msg: Image) -> None:
        if msg.encoding == "mono16":
            msg.encoding = "16UC1"
        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DepthRelabel()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
