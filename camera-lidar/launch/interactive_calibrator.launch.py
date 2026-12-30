"""TIER IV interactive camera-lidar calibrator for cam_b + Hesai ATX.

Starts: cam_b (camera-lidar/launch/cam_b.launch.py), a starting-guess TF
cam_b_optical_frame -> hesai_lidar, the calibrator GUI and RViz.
The lidar driver is NOT started here: run it yourself first (/lidar_points).
Relays (scripts/calib_relays.py): ATX scans re-stamped with the PC clock (the
lidar isn't time-synced; fine for a static scene) and thinned to every 6th
point, images throttled to 2 Hz (the tool froze/crashed drawing full-rate,
full-density data); camera_info given its frame_id.

  source ~/autoware/install/setup.bash
  ros2 launch camera-lidar/launch/interactive_calibrator.launch.py [x:=0.0 y:=0.0 z:=0.0]
      [keep_every:=6 image_hz:=2.0]   # lower load if the GUI freezes

Starting guess: lidar x forward / y left / z up renamed to camera x right /
y down / z forward (pure axis swap), lidar origin at (x, y, z) in the camera
frame (metres; camera axes). It only places the lidar points roughly on the
image; the calibrator replaces it with its result (also a static TF).

The GUI occasionally freezes (a drawing race inside the tool): press Pause
once a good frame is shown, and "Save pairs and result" often ("Load pairs"
restores them after a restart).

Workflow: in RViz use "Publish Point" (toolbar) to click a lidar point, then
click the same spot in the calibrator's image; repeat for 10-20 well-spread
pairs at different depths, then "Calibrate extrinsics" and
"Save pairs and result".
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from launch.actions import ExecuteProcess

HERE = os.path.dirname(os.path.abspath(__file__))
RELAYS = os.path.join(HERE, "..", "scripts", "calib_relays.py")
CAM_FRAME, LIDAR_FRAME = "cam_b_optical_frame", "hesai_lidar"


def generate_launch_description():
    x, y, z = LaunchConfiguration("x"), LaunchConfiguration("y"), LaunchConfiguration("z")
    keep, hz = LaunchConfiguration("keep_every"), LaunchConfiguration("image_hz")
    return LaunchDescription([
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("z", default_value="0.0"),
        DeclareLaunchArgument("keep_every", default_value="6", description="keep every Nth lidar point"),
        DeclareLaunchArgument("image_hz", default_value="2.0", description="images per second to the tool"),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(HERE, "cam_b.launch.py"))),
        Node(
            package="tf2_ros", executable="static_transform_publisher", name="initial_guess_tf",
            # quaternion of the axis swap R0 = [[0,-1,0],[0,0,-1],[1,0,0]] (p_cam = R0 p_lidar)
            arguments=["--x", x, "--y", y, "--z", z, "--qx", "0.5", "--qy", "-0.5", "--qz", "0.5", "--qw", "0.5",
                       "--frame-id", CAM_FRAME, "--child-frame-id", LIDAR_FRAME],
        ),
        # re-stamp + thin the lidar scans, fix camera_info's empty frame_id (see calib_relays.py)
        ExecuteProcess(
            cmd=["python3", RELAYS, "--ros-args", "-p", ["keep_every:=", keep], "-p", ["image_hz:=", hz], "-p", f"camera_frame:={CAM_FRAME}",
                 "-r", "cloud_in:=/lidar_points", "-r", "cloud_out:=/lidar_points_calib",
                 "-r", "info_in:=/cam_b/camera_info", "-r", "info_out:=/cam_b/camera_info_calib",
                 "-r", "image_in:=/cam_b/image_raw", "-r", "image_out:=/cam_b/image_calib"],
            additional_env={"PYTHONNOUSERSITE": "1"}, output="screen",
        ),
        Node(
            package="interactive_camera_lidar_calibrator", executable="interactive_calibrator",
            name="interactive_calibrator", output="screen",
            # pip NumPy 1.26 / OpenCV 5 in ~/.local break this tool; use the system packages
            additional_env={"PYTHONNOUSERSITE": "1"},
            parameters=[{
                "image_frame": CAM_FRAME, "lidar_frame": LIDAR_FRAME,
                "parent_frame": CAM_FRAME, "child_frame": LIDAR_FRAME,
                "use_compressed": False, "use_rectified": False,
                "use_calibration_api": False, "can_publish_tf": True,
                "camera_name": "cam_b",
                "delay_tolerance": 0.1,
            }],
            remappings=[("image", "/cam_b/image_calib"), ("camera_info", "/cam_b/camera_info_calib"),
                        ("pointcloud", "/lidar_points_calib")],
        ),
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", os.path.join(HERE, "interactive_calibrator.rviz")]),
    ])
