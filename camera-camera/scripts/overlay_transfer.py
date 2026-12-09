#!/usr/bin/env python3
"""Visual check of cam_a -> cam_b extrinsics: predict cam_b's board corners from cam_a.

For each chosen pair: board pose from cam_a (solvePnP on cam_a's detections), moved
into cam_b with R,t, projected with cam_b's intrinsics, drawn on cam_b's image next
to cam_b's own detections. Each panel = full cam_b frame + a zoom on the board.
Uses the cached detections written by stereo_extrinsics.py.

python3 -I overlay_transfer.py <pair dir> --left cam_a.yaml --right cam_b.yaml \
    --ext cam_a_to_cam_b.yaml --out overlay.jpg [--pairs 0003 0014 ...] \
    [--images <folder with right-*.png>] [--right-half]
"""
import argparse, os
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--left", required=True); ap.add_argument("--right", required=True)
ap.add_argument("--ext", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cols", type=int, default=6); ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--square", type=float, default=0.035)
ap.add_argument("--pairs", nargs="*")
ap.add_argument("--across", type=int, default=2, help="panels per row in the output grid")
ap.add_argument("--images", help="folder with right-*.png (default: the pair dir)")
ap.add_argument("--right-half", action="store_true",
                help="show only the right half of each full frame (hides the background)")
a = ap.parse_args()


def block(txt, key):
    i = txt.index(key); j = txt.index("[", i); k = txt.index("]", j)
    return np.array([float(v) for v in txt[j + 1:k].split(",")])


def intr(p):
    t = open(p).read()
    return block(t, "camera_matrix").reshape(3, 3), block(t, "distortion_coefficients")


K1, d1 = intr(a.left); K2, d2 = intr(a.right)
et = open(a.ext).read()
R = block(et, "\nR:").reshape(3, 3); t = block(et, "\nt:").reshape(3, 1)
obj = np.zeros((a.cols * a.rows, 3), np.float32)
obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
z = np.load(os.path.join(a.dir, f"pair_detections_{a.cols}x{a.rows}.npz"))
L, Rd, names = z["l"], z["r"], list(z["names"])


def predict(i):
    _, rv, tv = cv2.solvePnP(obj, L[i].reshape(-1, 1, 2), K1, d1)
    Rb, _ = cv2.Rodrigues(rv)
    pb = (R @ (Rb @ obj.T + tv) + t).T
    return cv2.projectPoints(pb, np.zeros(3), np.zeros(3), K2, d2)[0].reshape(-1, 2)


errs = [float(np.sqrt(np.mean(np.sum((predict(i) - Rd[i]) ** 2, axis=1)))) for i in range(len(L))]
if a.pairs:
    sel = [names.index(p) for p in a.pairs]
else:  # best, median, worst, and one more from the middle
    order = np.argsort(errs)
    sel = [order[0], order[len(order) // 2], order[3 * len(order) // 4], order[-1]]

panels = []
for i in sel:
    img = cv2.imread(os.path.join(a.images or a.dir, f"right-{names[i]}.png"))
    pred, det = predict(i), Rd[i]
    full = img.copy()
    for p in det:
        cv2.circle(full, tuple(np.int32(p)), 10, (0, 255, 0), 3)
    for p in pred:
        cv2.drawMarker(full, tuple(np.int32(p)), (0, 0, 255), cv2.MARKER_CROSS, 22, 3)
    if a.right_half:
        full = full[:, full.shape[1] // 2:]
    full = cv2.resize(full, (640 * full.shape[1] // img.shape[1], 512))
    # zoom: 8x around the board, so sub-pixel offsets become visible
    x0, y0 = det.min(0) - 30; x1, y1 = det.max(0) + 30
    x0, y0 = int(max(x0, 0)), int(max(y0, 0)); x1, y1 = int(x1), int(y1)
    crop = img[y0:y1, x0:x1]
    s = min(640 / crop.shape[1], 512 / crop.shape[0])
    zoom = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for p in det:
        cv2.circle(zoom, tuple(np.int32((p - [x0, y0]) * s)), 9, (0, 255, 0), 2)
    for p in pred:
        cv2.drawMarker(zoom, tuple(np.int32((p - [x0, y0]) * s)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    canvas = np.zeros((512, 640, 3), np.uint8); canvas[:zoom.shape[0], :zoom.shape[1]] = zoom
    row = np.hstack([full, canvas])
    cv2.putText(row, f"pair {names[i]}: RMS {errs[i]:.2f} px   green = cam_b detected, red + = predicted from cam_a",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    panels.append(row)
gap = 8  # white separator between panels
H, W = panels[0].shape[:2]
nr = -(-len(panels) // a.across)
grid = np.full((nr * H + (nr - 1) * gap, a.across * W + (a.across - 1) * gap, 3), 255, np.uint8)
for k, p in enumerate(panels):
    r, c = divmod(k, a.across)
    grid[r * (H + gap):r * (H + gap) + H, c * (W + gap):c * (W + gap) + W] = p
cv2.imwrite(a.out, grid)
print("wrote", a.out, "pairs", [names[i] for i in sel], "errs", [round(errs[i], 2) for i in sel])
