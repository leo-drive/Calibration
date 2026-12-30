#!/usr/bin/env python3
"""Project one live lidar scan onto one live cam_b image using a saved tf.yaml.

Points are coloured by depth (near = red, far = blue). Writes a JPEG, by default
into private-images/ because the picture shows the room.

  PYTHONNOUSERSITE=1 python3 camera-lidar/scripts/overlay_check.py \
      --tf camera-lidar/tf.yaml --intrinsics camera-camera/intrinsics/cam_b.yaml \
      --out private-images/camera-lidar/overlay_check.jpg
"""
import argparse

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="camera-lidar/tf.yaml")
    ap.add_argument("--intrinsics", default="camera-camera/intrinsics/cam_b.yaml")
    ap.add_argument("--image", default="/cam_b/image_raw")
    ap.add_argument("--cloud", default="/lidar_points")
    ap.add_argument("--out", default="private-images/camera-lidar/overlay_check.jpg")
    ap.add_argument("--max-depth", type=float, default=8.0)
    a = ap.parse_args()

    tf = yaml.safe_load(open(a.tf))
    tf = next(iter(next(iter(tf.values())).values()))  # parent -> child -> pose
    R = Rotation.from_euler("xyz", [tf["roll"], tf["pitch"], tf["yaw"]]).as_matrix()
    t = np.array([tf["x"], tf["y"], tf["z"]])
    ci = yaml.safe_load(open(a.intrinsics))
    K = np.array(ci["camera_matrix"]["data"]).reshape(3, 3)
    D = np.array(ci["distortion_coefficients"]["data"])

    rclpy.init()
    node = Node("overlay_check")
    got = {}
    node.create_subscription(Image, a.image, lambda m: got.setdefault("img", m), 2)
    node.create_subscription(PointCloud2, a.cloud, lambda m: got.setdefault("pc", m),
                             qos_profile_sensor_data)
    while rclpy.ok() and len(got) < 2:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()

    m = got["img"]
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if m.encoding == "rgb8" else img.copy()
    s = point_cloud2.read_points(got["pc"], field_names=("x", "y", "z"))
    pts = np.stack([s["x"], s["y"], s["z"]], 1).astype(np.float64)
    pts = pts[np.isfinite(pts).all(1)]

    cam = pts @ R.T + t
    keep = (cam[:, 2] > 0.3) & (cam[:, 2] < a.max_depth)
    cam = cam[keep]
    uv, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, D)
    uv = uv.reshape(-1, 2)
    h, w = img.shape[:2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv, z = uv[inside].astype(int), cam[inside, 2]

    hue = (np.clip(z / a.max_depth, 0, 1) * 120).astype(np.uint8)  # 0 red .. 120 blue
    col = cv2.cvtColor(np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], 1)[None],
                       cv2.COLOR_HSV2BGR)[0]
    for (u, v), c in zip(uv[np.argsort(-z)], col[np.argsort(-z)]):
        cv2.circle(img, (int(u), int(v)), 2, tuple(int(x) for x in c), -1)
    cv2.imwrite(a.out, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{len(uv)} points drawn -> {a.out}")


if __name__ == "__main__":
    main()
