"""
Project 3: Count objects and name their colours.

The camera only sees numbers. We find round shapes with the Hough circle
transform, then read the hue (colour angle) in the middle of each one.

Run:  python 03_count_objects/count.py
"""
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

img = cv2.imread(str(ROOT / "data" / "smarties.png"))
grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
grey = cv2.medianBlur(grey, 5)  # median blur keeps round edges sharp

# 1. Find circles. minDist stops two detections on the same sweet,
#    and the radius range matches the size of the sweets in this photo.
circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, dp=1, minDist=35,
                           param1=100, param2=22, minRadius=20, maxRadius=35)
circles = np.round(circles[0]).astype(int) if circles is not None else []

# 2. HSV separates colour (hue) from brightness, so shadows matter less.
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def colour_name(h, s, v):
    if v < 90:
        return "brown"
    if h < 4 or h >= 170:
        return "red"
    if h < 22:
        return "orange"
    if h < 85:
        return "green"
    if h < 135:
        return "blue"
    return "other"


names = []
for x, y, r in circles:
    patch = hsv[max(y - 5, 0):y + 5, max(x - 5, 0):x + 5].reshape(-1, 3)
    h, s, v = np.median(patch, axis=0)
    name = colour_name(h, s, v)
    names.append(name)
    cv2.circle(img, (x, y), r, (0, 0, 0), 2)
    cv2.putText(img, name, (x - r, y - r - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

print(f"Found {len(names)} sweets")
for name, n in Counter(names).most_common():
    print(f"  {name:<7} {n}")
cv2.imwrite(str(OUT / "counted.jpg"), img)
print(f"Saved counted.jpg to {OUT}")
