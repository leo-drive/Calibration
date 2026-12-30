# Camera-lidar calibration

Companion files for post 2, *Camera-LiDAR Calibration*: cam_b (ISX031, 60°)
calibrated to a Hesai ATX lidar with click pairs in TIER IV's
`interactive_camera_lidar_calibrator`.

## Files

| File | What it is |
|---|---|
| `launch/interactive_calibrator.launch.py` | Starts the camera, a starting pose ($R_0$, only for drawing), the relay, the tool and RViz |
| `launch/cam_b.launch.py` | cam_b alone, with the intrinsics from `camera-camera/intrinsics/cam_b.yaml` |
| `launch/interactive_calibrator.rviz` | RViz view for picking lidar points |
| `scripts/calib_relays.py` | Re-stamps lidar scans with the PC clock, thins them, slows images to 2 Hz |
| `scripts/overlay_check.py` | Projects one live scan onto one live image with a saved result |
| `pairs/` | The 18 final pairs: `object_points.txt` (x y z in the lidar frame, m), `image_points.txt` (u v, px) |
| `tf.yaml` | The result: pose of `hesai_lidar` in `cam_b_optical_frame` (x y z in m, roll pitch yaw in rad) |

## Run it

Needs ROS 2 Humble and Autoware's calibration tools
([tier4/CalibrationTools](https://github.com/tier4/CalibrationTools)).

1. Start your lidar driver so it publishes `/lidar_points` in frame `hesai_lidar`.
2. Start everything else:
   ```
   source ~/autoware/install/setup.bash
   ros2 launch camera-lidar/launch/interactive_calibrator.launch.py
   ```
3. If the tool freezes, untick **Show pointcloud** before starting the lidar.
4. Pause the view. In RViz, click a lidar point with **Publish Point**, then
   click the same spot in the tool's image. Repeat for 15 or more pairs,
   spread across the image and over depth, near ones included.
5. Keep **RANSAC off**, press **Calibrate extrinsics**, then
   **Save pairs and result**. Save often: **Load pairs** restores them after a
   crash.
6. Check the result on a live scan:
   ```
   PYTHONNOUSERSITE=1 python3 camera-lidar/scripts/overlay_check.py \
       --tf camera-lidar/tf.yaml --intrinsics camera-camera/intrinsics/cam_b.yaml
   ```
   The overlay shows the room, so it is written to the gitignored `private-images/`.

## Result

| | |
|---|---|
| Camera position, lidar frame | 14.4 cm right, 1.4 cm behind, 2.5 cm below |
| Distance between origins | 14.7 cm |
| Camera's viewing direction | 12.7° left and 3.3° up of the lidar's |
| Fit RMS error (median) | 7.8 px (7.5 px) |
| Held-out error (leave one pair out) | median 9.2 px, worst 20.6 px |

No calibration images are published. The overlay figure in the post is an
artificial scene built with these numbers.
