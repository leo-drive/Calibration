# Sensor Calibration Project

Hands-on exploration of camera-camera, camera-lidar, and lidar-lidar
calibration — built by actually calibrating a real sensor rig. This 
repo is the **companion repo for a blog series** on the same topic.

## Goal

Write a blog series that teaches another engineer, who has never calibrated
a sensor before, how to calibrate camera-camera, camera-lidar, and
lidar-lidar pairs — the reasoning behind method choices, not just the steps.
The posts stay narrative and readable; **this repo is where the actual
code, configs, data, and detailed results live**, linked from each post for
readers who want to reproduce the work.

## Project structure

```
Calibration/
├── README.md              this file
├── camera-camera/          scripts, configs, data, detailed results — linked from the blog post
├── camera-lidar/           scripts, configs, data, detailed results — linked from the blog post
└── lidar-lidar/             scripts, configs, data, detailed results — linked from the blog post
```

## Calibration images

The calibration images are not in this repository. Only the overlay check
(`camera-camera/extrinsics/pair1/overlay_cam_a_to_cam_b.jpg`, also used in
the blog post) shows parts of them. The results (intrinsics, extrinsics, error
numbers) and the detected corner positions (`detections_*.npz`) are here;
they come from the full image sets.
