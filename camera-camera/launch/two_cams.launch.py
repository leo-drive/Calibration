"""Two ISX031 60° GMSL cameras (PCIe-NPL54 card) as ROS2 image topics.

  cam_a: board 1 port 0 -> /dev/video100 -> /cam_a/image_raw
  cam_b: board 1 port 2 -> /dev/video102 -> /cam_b/image_raw

Run:  ros2 launch camera-camera/launch/two_cams.launch.py
"""
from launch import LaunchDescription
from launch_ros.actions import Node

CAMS = {"cam_a": "/dev/video100", "cam_b": "/dev/video102"}


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="v4l2_camera",
            executable="v4l2_camera_node",
            name=name,
            namespace=name,
            parameters=[{
                "video_device": dev,
                "pixel_format": "UYVY",
                "output_encoding": "rgb8",
                "image_size": [1920, 1536],
                "camera_name": name,
                "camera_frame_id": f"{name}_optical_frame",
            }],
        )
        for name, dev in CAMS.items()
    ])
