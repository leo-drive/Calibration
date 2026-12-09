#!/usr/bin/env python3
"""Solve and audit one camera's intrinsics from frames saved by capture_static.py.

Usage: python3 -I check_intrinsics.py <dir with left-*.png> --cols 6 --rows 4 --square 0.035 \
           [--save cam_a.yaml --name cam_a]

Corner detections are cached in <dir>/detections_<cols>x<rows>.npz and reused.
Reports RMS reprojection error for a few distortion-model variants (only the
plumb_bob k3=0 one is kept and saved), the worst views, and how well the
detected corners cover the image (a 4x4 grid of cells).
Works with OpenCV 4 and 5 (corner arrays are reshaped to (N,1,2)).
"""
import argparse, glob, sys
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--square", type=float, default=0.035)
ap.add_argument("--max-view-err", type=float, default=0, help="drop views above this per-view RMS (px) and re-solve")
ap.add_argument("--save", help="write the plumb_bob k3=0 result as a ROS camera_info YAML to this path")
ap.add_argument("--name", default="camera", help="camera_name for --save")
a = ap.parse_args()

files = sorted(glob.glob(f"{a.dir}/left-*.png")) or sorted(glob.glob(f"{a.dir}/*.png"))
pattern = (a.cols, a.rows)
obj = np.zeros((a.cols * a.rows, 3), np.float32)
obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square

objp, imgp, names, size = [], [], [], None
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
cache = f"{a.dir}/detections_{a.cols}x{a.rows}.npz"
try:
    z = np.load(cache)
    imgp = [c.reshape(-1, 1, 2).astype(np.float32) for c in z["corners"]]
    names = list(z["names"]); size = tuple(int(v) for v in z["size"]); objp = [obj] * len(imgp)
    files = []
    print(f"loaded {len(imgp)} cached detections from {cache}")
except (FileNotFoundError, KeyError):
    pass
for f in files:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    size = g.shape[::-1]
    ok, c = cv2.findChessboardCorners(g, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        continue
    c = cv2.cornerSubPix(g, c.reshape(-1, 1, 2).astype(np.float32), (11, 11), (-1, -1), crit)
    objp.append(obj); imgp.append(c); names.append(f.split("/")[-1])
if files:
    print(f"OpenCV {cv2.__version__}: board found in {len(imgp)}/{len(files)} images, size {size}")
    np.savez(cache, corners=np.array([c.reshape(-1, 2) for c in imgp]), names=np.array(names), size=np.array(size))
if len(imgp) < 10:
    sys.exit("too few detections")

if a.max_view_err:
    # one pass with all views, then drop views whose own RMS exceeds the threshold
    _, K0, d0, rv0, tv0 = cv2.calibrateCamera(objp, imgp, size, None, None, flags=cv2.CALIB_FIX_K3)
    keep = []
    for k, (o, i, r, t) in enumerate(zip(objp, imgp, rv0, tv0)):
        p, _ = cv2.projectPoints(o, r, t, K0, d0)
        if np.sqrt(np.mean(np.sum((p - i) ** 2, axis=2))) <= a.max_view_err:
            keep.append(k)
    print(f"keeping {len(keep)}/{len(imgp)} views with per-view RMS <= {a.max_view_err} px")
    objp = [objp[k] for k in keep]; imgp = [imgp[k] for k in keep]; names = [names[k] for k in keep]

variants = {
    "plumb_bob k3=0 (ROS default)": cv2.CALIB_FIX_K3,
    "plumb_bob k1-k3": 0,
    "rational (k1-k6)": cv2.CALIB_RATIONAL_MODEL,
}
# The other variants are printed for comparison only; the k3=0 model is the one
# kept (saved, and used for the per-view errors below), whatever its RMS.
kept = None
for name, flags in variants.items():
    rms, K, d, rv, tv = cv2.calibrateCamera(objp, imgp, size, None, None, flags=flags)
    hfov = np.degrees(2 * np.arctan(size[0] / (2 * K[0, 0])))
    print(f"\n[{name}] RMS {rms:.3f} px  fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f}  HFOV {hfov:.1f} deg")
    print("  dist", np.array2string(d.ravel(), precision=4, suppress_small=True))
    if flags == cv2.CALIB_FIX_K3:
        kept = (rms, K, d, rv, tv)

rms0, K, d, rv, tv = kept
if a.save:
    fmt = lambda v: ", ".join(f"{x:.6f}" for x in np.asarray(v).ravel())
    P = np.hstack([K, np.zeros((3, 1))])
    with open(a.save, "w") as fh:
        fh.write(f"""# {len(imgp)} views, RMS reprojection error {rms0:.3f} px (OpenCV {cv2.__version__}, plumb_bob, k3 fixed at 0)
image_width: {size[0]}
image_height: {size[1]}
camera_name: {a.name}
camera_matrix:
  rows: 3
  cols: 3
  data: [{fmt(K)}]
distortion_model: plumb_bob
distortion_coefficients:
  rows: 1
  cols: 5
  data: [{fmt(d.ravel()[:5])}]
rectification_matrix:
  rows: 3
  cols: 3
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
projection_matrix:
  rows: 3
  cols: 4
  data: [{fmt(P)}]
""")
    print(f"\nsaved {a.save}")
err = []
for o, i, r, t in zip(objp, imgp, rv, tv):
    p, _ = cv2.projectPoints(o, r, t, K, d)
    err.append(np.sqrt(np.mean(np.sum((p - i) ** 2, axis=2))))
err = np.array(err)
print(f"\nPer-view RMS (k3=0 model): median {np.median(err):.3f}, max {err.max():.3f}")
for k in np.argsort(err)[::-1][:5]:
    print(f"  {names[k]}: {err[k]:.3f} px")

pts = np.concatenate(imgp).reshape(-1, 2)
gx = np.clip((pts[:, 0] / size[0] * 4).astype(int), 0, 3)
gy = np.clip((pts[:, 1] / size[1] * 4).astype(int), 0, 3)
grid = np.zeros((4, 4), int)
np.add.at(grid, (gy, gx), 1)
print("\nCorner coverage (4x4 grid over the image, corners per cell):")
for row in grid:
    print("  " + " ".join(f"{v:5d}" for v in row))
