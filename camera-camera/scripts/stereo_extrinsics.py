#!/usr/bin/env python3
"""Extrinsics between two cameras with cv2.stereoCalibrate (intrinsics fixed).

Usage:
  python3 -I stereo_extrinsics.py <pair dir with left-*/right-*.png> \
      --left camera-camera/intrinsics/cam_a.yaml --right camera-camera/intrinsics/cam_b.yaml \
      --cols 6 --rows 4 --square 0.035 --save camera-camera/extrinsics/cam_a_to_cam_b.yaml

The cameras are NOT a stereo/depth pair: this is general two-camera extrinsic
calibration from a shared, simultaneously visible board. Reports:
  - stereoCalibrate RMS and per-pair error
  - R, t of cam_a -> cam_b (p_b = R p_a + t), angle between optical axes, baseline
  - held-out transfer error: board pose from cam_a (solvePnP) pushed through
    R,t and projected into cam_b, compared to cam_b's detections, for pairs
    left out of the solve (5-fold)
Works with OpenCV 4 and 5.
"""
import argparse, glob, os, sys
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--left", required=True)
ap.add_argument("--right", required=True)
ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--square", type=float, default=0.035)
ap.add_argument("--save")
a = ap.parse_args()


def load_yaml(p):
    # ROS camera_info YAML isn't OpenCV-FileStorage format: parse the data lines by hand
    txt = open(p).read()
    def block(key):
        i = txt.index(key); j = txt.index("data:", i); k = txt.index("]", j)
        return np.array([float(v) for v in txt[txt.index("[", j) + 1:k].split(",")])
    K = block("camera_matrix").reshape(3, 3)
    d = block("distortion_coefficients")
    w = int(txt.split("image_width:")[1].split()[0]); h = int(txt.split("image_height:")[1].split()[0])
    return K, d, (w, h)


K1, d1, size = load_yaml(a.left)
K2, d2, _ = load_yaml(a.right)
pattern = (a.cols, a.rows)
obj = np.zeros((a.cols * a.rows, 3), np.float32)
obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square

cache = os.path.join(a.dir, f"pair_detections_{a.cols}x{a.rows}.npz")
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
if os.path.exists(cache):
    z = np.load(cache)
    L = [c.reshape(-1, 1, 2).astype(np.float32) for c in z["l"]]
    R_ = [c.reshape(-1, 1, 2).astype(np.float32) for c in z["r"]]
    names = list(z["names"])
    print(f"loaded {len(L)} cached pairs")
else:
    L, R_, names = [], [], []
    for lf in sorted(glob.glob(os.path.join(a.dir, "left-*.png"))):
        rf = lf.replace("left-", "right-")
        if not os.path.exists(rf):
            continue
        cs = []
        for f in (lf, rf):
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            ok, c = cv2.findChessboardCorners(g, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                break
            cs.append(cv2.cornerSubPix(g, c.reshape(-1, 1, 2).astype(np.float32), (11, 11), (-1, -1), crit))
        if len(cs) < 2:
            print(f"  skip {os.path.basename(lf)}: board not found in both")
            continue
        # same-board-frame check: the first->last corner direction must agree in both images
        vl, vr = cs[0].reshape(-1, 2), cs[1].reshape(-1, 2)
        if np.dot(vl[-1] - vl[0], vr[-1] - vr[0]) < 0:
            print(f"  skip {os.path.basename(lf)}: corner order flipped between cameras")
            continue
        L.append(cs[0]); R_.append(cs[1]); names.append(os.path.basename(lf)[5:9])
    np.savez(cache, l=np.array([c.reshape(-1, 2) for c in L]), r=np.array([c.reshape(-1, 2) for c in R_]), names=np.array(names))
print(f"OpenCV {cv2.__version__}: {len(L)} usable pairs")
if len(L) < 8:
    sys.exit("too few pairs")


def solve(idx):
    o = [obj] * len(idx)
    out = cv2.stereoCalibrate(o, [L[i] for i in idx], [R_[i] for i in idx], K1, d1, K2, d2, size,
                              flags=cv2.CALIB_FIX_INTRINSIC,
                              criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7))
    return out[0], out[5], out[6]


def transfer_err(i, R, t):
    ok, rv, tv = cv2.solvePnP(obj, L[i], K1, d1)
    Rb, _ = cv2.Rodrigues(rv)
    pa = (Rb @ obj.T + tv).T            # board corners in cam_a frame
    pb = (R @ pa.T + t.reshape(3, 1)).T  # ... in cam_b frame
    proj, _ = cv2.projectPoints(pb, np.zeros(3), np.zeros(3), K2, d2)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - R_[i].reshape(-1, 2)) ** 2, axis=1)))), float(tv.ravel()[2])


all_idx = list(range(len(L)))
rms, R, t = solve(all_idx)
rpy = cv2.RQDecomp3x3(R)[0]
axis_angle = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))  # angle between the two optical (z) axes
print(f"\nstereoCalibrate RMS {rms:.3f} px over {len(L)} pairs (intrinsics fixed)")
print(f"cam_a -> cam_b  (p_b = R p_a + t)")
print("  R =\n" + np.array2string(R, precision=5, suppress_small=True))
print(f"  t = {np.array2string(t.ravel(), precision=4)} m   |t| = {np.linalg.norm(t) * 100:.1f} cm")
print(f"  angle between optical axes {axis_angle:.2f} deg   (RQ euler x,y,z: {rpy[0]:.2f}, {rpy[1]:.2f}, {rpy[2]:.2f} deg)")

per = [transfer_err(i, R, t) for i in all_idx]
print(f"\nIn-sample transfer error cam_a->cam_b: median {np.median([p[0] for p in per]):.2f} px, max {max(p[0] for p in per):.2f} px")
worst = np.argsort([p[0] for p in per])[::-1][:5]
for k in worst:
    print(f"  pair {names[k]}: {per[k][0]:.2f} px  (board {per[k][1]:.2f} m from cam_a)")

# 5-fold held-out check
rng = np.random.default_rng(0)
perm = rng.permutation(len(L)); folds = np.array_split(perm, 5)
held, axes, bases = [], [], []
for f in folds:
    train = [i for i in all_idx if i not in set(f)]
    _, Rk, tk = solve(train)
    held += [transfer_err(i, Rk, tk)[0] for i in f]
    axes.append(np.degrees(np.arccos(np.clip(Rk[2, 2], -1, 1)))); bases.append(np.linalg.norm(tk) * 100)
print(f"\nHeld-out (5-fold) transfer error: median {np.median(held):.2f} px, 90th pct {np.percentile(held, 90):.2f} px")
print(f"Fold spread: axis angle {min(axes):.2f}-{max(axes):.2f} deg, baseline {min(bases):.1f}-{max(bases):.1f} cm")

if a.save:
    with open(a.save, "w") as fh:
        fh.write(f"# cam_a -> cam_b extrinsics, p_b = R p_a + t (metres). stereoCalibrate, intrinsics fixed.\n")
        fh.write(f"# {len(L)} pairs, RMS {rms:.3f} px, held-out transfer median {np.median(held):.2f} px\n")
        fh.write(f"# optical-axis angle {axis_angle:.2f} deg, baseline {np.linalg.norm(t) * 100:.1f} cm\n")
        fh.write("R: [" + ", ".join(f"{v:.8f}" for v in R.ravel()) + "]\n")
        fh.write("t: [" + ", ".join(f"{v:.6f}" for v in t.ravel()) + "]\n")
    print(f"\nsaved {a.save}")
