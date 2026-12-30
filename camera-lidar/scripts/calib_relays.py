#!/usr/bin/env python3
"""Small relays so TIER IV's interactive calibrator accepts cam_b + ATX data.

1. Lidar scans re-stamped with this PC's clock on arrival. The ATX is not
   time-synchronised (no PTP/GPS), so its own stamps never match the camera's
   and the calibrator never pairs an image with a scan. Fine for a STATIC
   scene; not a substitute for real time sync on a moving rig.
2. Lidar scans thinned to every `keep_every`-th point: the calibrator draws
   every point on the image in a background thread and crashed (Qt paint race)
   with the full 174k-point scans.
3. camera_info republished with the image's frame_id: v4l2_camera leaves
   camera_info's frame_id empty when it loads a calibration file.
4. Images throttled to `image_hz` (default 2): the calibrator's window froze
   ("not responding") on full-size 1920x1536 images at 30 Hz.

  python3 calib_relays.py --ros-args -p keep_every:=3 -p camera_frame:=cam_b_optical_frame \
      -r cloud_in:=/lidar_points -r cloud_out:=/lidar_points_calib \
      -r info_in:=/cam_b/camera_info -r info_out:=/cam_b/camera_info_calib \
      -r image_in:=/cam_b/image_raw -r image_out:=/cam_b/image_calib
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2


class Relays(Node):
    def __init__(self):
        super().__init__("calib_relays")
        self.keep = max(1, self.declare_parameter("keep_every", 3).value)
        self.frame = self.declare_parameter("camera_frame", "cam_b_optical_frame").value
        self.cloud_pub = self.create_publisher(PointCloud2, "cloud_out", qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, "info_out", qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "cloud_in", self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "info_in", self.on_info, qos_profile_sensor_data)
        self.period = 1.0 / self.declare_parameter("image_hz", 2.0).value
        self.last_image = 0.0
        self.image_pub = self.create_publisher(Image, "image_out", qos_profile_sensor_data)
        self.create_subscription(Image, "image_in", self.on_image, qos_profile_sensor_data)

    def on_image(self, m):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_image >= self.period:
            self.last_image = now
            self.image_pub.publish(m)

    def on_cloud(self, m):
        m.header.stamp = self.get_clock().now().to_msg()
        if self.keep > 1:
            rows = np.frombuffer(bytes(m.data), np.uint8).reshape(-1, m.point_step)[:: self.keep]
            m.data = rows.tobytes()
            m.height, m.width = 1, len(rows)
            m.row_step = m.point_step * len(rows)
        self.cloud_pub.publish(m)

    def on_info(self, m):
        m.header.frame_id = self.frame
        self.info_pub.publish(m)


def main():
    rclpy.init()
    rclpy.spin(Relays())


if __name__ == "__main__":
    main()
