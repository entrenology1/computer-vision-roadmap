"""
Project 5: Measure your camera's lens.

Every lens bends straight lines a little. Photograph a chessboard from
different angles, and OpenCV works out the focal length, the optical
centre and the distortion, then straightens the photo.

Run:  python 05_camera_calibration/calibrate.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

PATTERN = (9, 6)  # inner corners per row and per column on the printed board

# 1. The real-world position of every corner (the board is flat, so z = 0).
board = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
board[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)

world_points, image_points = [], []
files = sorted((ROOT / "data").glob("left*.jpg"))
for f in files:
    grey = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    found, corners = cv2.findChessboardCorners(grey, PATTERN)
    if not found:
        continue
    # 2. Refine every corner to a fraction of a pixel.
    corners = cv2.cornerSubPix(grey, corners, (11, 11), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    world_points.append(board)
    image_points.append(corners)

print(f"Chessboard found in {len(image_points)} of {len(files)} photos")

# 3. Solve for the camera: K is the camera matrix, dist the lens distortion.
rms, K, dist, _, _ = cv2.calibrateCamera(world_points, image_points, grey.shape[::-1], None, None)
print(f"Average reprojection error: {rms:.3f} pixels (under 0.5 is good)")
print(f"Focal length: fx = {K[0, 0]:.1f} px, fy = {K[1, 1]:.1f} px")
print(f"Optical centre: ({K[0, 2]:.1f}, {K[1, 2]:.1f})")
print("Distortion (k1, k2, p1, p2, k3):", np.round(dist.ravel(), 4))

# 4. Straighten one photo with what we measured.
img = cv2.imread(str(files[-1]))
fixed = cv2.undistort(img, K, dist)
cv2.imwrite(str(OUT / "before_after.jpg"), np.hstack([img, fixed]))
np.savez(OUT / "camera.npz", K=K, dist=dist)
print(f"Saved before_after.jpg and camera.npz to {OUT}")
