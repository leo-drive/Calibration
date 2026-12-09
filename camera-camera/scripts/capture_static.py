#!/usr/bin/env python3
"""Capture calibration views only when the checkerboard is held still.

Hand-held boards blur and, on rolling-shutter sensors, get stretched while
moving; ROS's cameracalibrator grabs frames mid-motion. This script saves a
frame only after the detected corners have stayed put (< --still-px) for
--still-frames consecutive detections, and the board region is sharp.

Mono  (intrinsics):  capture_static.py --cams cam_a --out <dir>
Pair  (extrinsics):  capture_static.py --cams cam_a cam_b --out <dir>
  In pair mode both cameras must see the whole board and both must be still;
  images are saved as left-NNNN.png (first cam) / right-NNNN.png (second cam).
  The GMSL cameras are hardware-synchronised; stillness is still required in
  both, to avoid motion blur and rolling-shutter stretch.

Keys in the preview window: q quit, space force-save current view, u undo last.
Run with system OpenCV 4 + ROS:  PYTHONNOUSERSITE=1 python3 capture_static.py ...
"""
import argparse, os, time
import numpy as np
import cv2
import rclpy
from sensor_msgs.msg import Image

ap = argparse.ArgumentParser()
ap.add_argument("--cams", nargs="+", default=["cam_a"])
ap.add_argument("--out", required=True)
ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--still-px", type=float, default=0.7, help="max corner motion between detections (full-res px)")
ap.add_argument("--still-frames", type=int, default=5)
ap.add_argument("--min-sharp", type=float, default=60.0, help="min Laplacian variance on the board region")
ap.add_argument("--min-gap", type=float, default=1.5, help="seconds between saves")
ap.add_argument("--min-move", type=float, default=40.0, help="board must move this far (px, mean corner) from the last saved pose")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
pattern = (a.cols, a.rows)
names = ["left", "right"][: len(a.cams)]
idx = len([f for f in os.listdir(a.out) if f.startswith("left-")])

rclpy.init()
node = rclpy.create_node("capture_static")
latest = {}
def cb(cam):
    def f(m):
        latest[cam] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
    return f
for c in a.cams:
    node.create_subscription(Image, f"/{c}/image_raw", cb(c), 1)

crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)

def detect(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s = 0.5
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return g, None, 0.0
    c = cv2.cornerSubPix(g, (c.reshape(-1, 1, 2) / s).astype(np.float32), (11, 11), (-1, -1), crit)
    x0, y0 = c.reshape(-1, 2).min(0).astype(int); x1, y1 = c.reshape(-1, 2).max(0).astype(int)
    sharp = cv2.Laplacian(g[max(y0, 0):y1, max(x0, 0):x1], cv2.CV_64F).var()
    return g, c, sharp

prev, still, last_save, last_saved_corners, saved_masks = None, 0, 0.0, None, []
cover = None
print(f"saving to {a.out}; hold the board still to capture. q to quit.")
t_start = time.time()
while rclpy.ok():
    rclpy.spin_once(node, timeout_sec=0.05)
    if len(latest) < len(a.cams):
        missing = [f"/{c}/image_raw" for c in a.cams if c not in latest]
        wait = np.zeros((200, 900, 3), np.uint8)
        cv2.putText(wait, f"waiting for {' '.join(missing)} ({time.time() - t_start:.0f}s)", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.putText(wait, "are the camera nodes running? (two_cams.launch.py)", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("capture_static", wait)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue
    frames = [latest[c].copy() for c in a.cams]
    dets = [detect(f) for f in frames]
    ok = all(d[1] is not None for d in dets)
    status, color = "no board", (0, 0, 255)
    if ok:
        cur = np.concatenate([d[1].reshape(-1, 2) for d in dets])
        # 180-degree flip guard for pair mode: first corner should be on the same side of the board in both views
        if len(dets) == 2:
            v = [d[1].reshape(-1, 2) for d in dets]
            if np.dot(v[0][-1] - v[0][0], v[1][-1] - v[1][0]) < 0:
                ok, status = False, "corner order flipped between cams"
    if ok:
        motion = np.abs(cur - prev).max() if prev is not None and prev.shape == cur.shape else 1e9
        prev = cur
        still = still + 1 if motion < a.still_px else 0
        sharp = min(d[2] for d in dets)
        moved = last_saved_corners is None or np.linalg.norm(cur - last_saved_corners, axis=1).mean() > a.min_move
        status = f"motion {min(motion, 99):.2f}px  sharp {sharp:.0f}  still {still}/{a.still_frames}"
        color = (0, 200, 255)
        if not moved:
            status += "  (move to a new pose)"
        elif sharp < a.min_sharp:
            status += "  (blurry - more light?)"
        elif still >= a.still_frames and time.time() - last_save > a.min_gap:
            for n, f in zip(names, frames):
                cv2.imwrite(os.path.join(a.out, f"{n}-{idx:04d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            print(f"saved #{idx}  motion {motion:.2f}px  sharp {sharp:.0f}")
            idx += 1; last_save = time.time(); last_saved_corners = cur.copy(); still = 0
            saved_masks.append([d[1].reshape(-1, 2) for d in dets])
            color = (0, 255, 0)
    else:
        prev, still = None, 0
    # preview: each camera side by side, saved corners accumulated as dots (coverage)
    tiles = []
    for k, (f, d) in enumerate(zip(frames, dets)):
        t = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        for s in saved_masks:
            for p in s[k]:
                cv2.circle(t, tuple(int(v) for v in p), 6, (255, 128, 0), -1)
        if d[1] is not None:
            cv2.drawChessboardCorners(t, pattern, d[1], True)
        tiles.append(cv2.resize(t, (800, 640)))
    view = np.hstack(tiles)
    cv2.putText(view, f"saved {idx}  |  {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.imshow("capture_static", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord(" ") and ok:
        for n, f in zip(names, frames):
            cv2.imwrite(os.path.join(a.out, f"{n}-{idx:04d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        print(f"force-saved #{idx}"); idx += 1; saved_masks.append([d[1].reshape(-1, 2) for d in dets])
    if k == ord("u") and idx > 0:
        idx -= 1
        for n in names:
            p = os.path.join(a.out, f"{n}-{idx:04d}.png")
            if os.path.exists(p):
                os.remove(p)
        if saved_masks:
            saved_masks.pop()
        print(f"removed #{idx}")
cv2.destroyAllWindows()
print(f"{idx} views in {a.out}")
