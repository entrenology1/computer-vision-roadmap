"""
Project 4: Find a known object inside a messy scene.

ORB finds small, distinctive corners (keypoints) in both photos,
we match them, and a homography works out exactly where the box sits.
This is the same idea behind panorama stitching and augmented reality.

Run:  python 04_find_object/find_object.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

obj = cv2.imread(str(ROOT / "data" / "box.png"), cv2.IMREAD_GRAYSCALE)
scene = cv2.imread(str(ROOT / "data" / "box_in_scene.png"), cv2.IMREAD_GRAYSCALE)

# 1. Detect up to 1000 keypoints and describe each one with a 256-bit fingerprint.
orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(obj, None)
kp2, des2 = orb.detectAndCompute(scene, None)
print(f"Keypoints: {len(kp1)} on the box, {len(kp2)} in the scene")

# 2. Match fingerprints. Lowe's ratio test keeps a match only if it is
#    clearly better than the second-best option.
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
pairs = matcher.knnMatch(des1, des2, k=2)
good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
print(f"Good matches after the ratio test: {len(good)}")

# 3. Homography: the 3x3 matrix that maps the box photo onto the scene.
#    RANSAC ignores the wrong matches (outliers).
src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
inliers = int(mask.sum())
print(f"Matches that agree with one position (inliers): {inliers}")

# 4. Project the four corners of the box into the scene and draw the outline.
h, w = obj.shape
corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
outline = cv2.perspectiveTransform(corners, H)
result = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
cv2.polylines(result, [np.int32(outline)], True, (0, 0, 255), 3)
cv2.imwrite(str(OUT / "found.jpg"), result)

drawn = cv2.drawMatches(obj, kp1, scene, kp2, [g for g, k in zip(good, mask.ravel()) if k][:40],
                        None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(str(OUT / "matches.jpg"), drawn)
print(f"Saved found.jpg and matches.jpg to {OUT}")
