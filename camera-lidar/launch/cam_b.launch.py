"""cam_b only (ISX031 60° GMSL, PCIe-NPL54 board 1 port 2) as a ROS2 image topic.

  /dev/video102 -> /cam_b/image_raw   (frame cam_b_optical_frame)
  /cam_b/camera_info carries the Phase 1 intrinsics (camera-camera/intrinsics/cam_b.yaml).

Run:  ros2 launch camera-lidar/launch/cam_b.launch.py
"""
import os
from launch import LaunchDescription
from launch_ros.actions import Node

INTRINSICS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "camera-camera", "intrinsics", "cam_b.yaml")


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="v4l2_camera",
            executable="v4l2_camera_node",
            name="cam_b",
            namespace="cam_b",
            parameters=[{
                "video_device": "/dev/video102",
                "pixel_format": "UYVY",
                "output_encoding": "rgb8",
                "image_size": [1920, 1536],
                "camera_name": "cam_b",
                "camera_frame_id": "cam_b_optical_frame",
                "camera_info_url": "file://" + os.path.normpath(INTRINSICS),
            }],
        )
    ])
