"""
Project 2: Find the edges in a photo.

Blur removes noise, Sobel measures how fast brightness changes,
and Canny turns those changes into thin, clean edge lines.

Run:  python 02_filters_edges/edges.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

img = cv2.imread(str(ROOT / "data" / "building.jpg"))
grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Gaussian blur: every pixel becomes a weighted average of its 5x5 neighbours.
blur = cv2.GaussianBlur(grey, (5, 5), 0)

# 2. Sobel: how quickly brightness changes left-right (x) and up-down (y).
gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
strength = np.sqrt(gx ** 2 + gy ** 2)
strength = np.uint8(255 * strength / strength.max())

# 3. Canny: keeps only thin, connected edges.
#    Below 50 = not an edge, above 150 = strong edge, in between = kept only if touching a strong edge.
edges = cv2.Canny(blur, 50, 150)

edge_share = 100 * np.count_nonzero(edges) / edges.size
print(f"Canny marked {edge_share:.1f}% of the pixels as edges")

cv2.imwrite(str(OUT / "sobel.jpg"), strength)
cv2.imwrite(str(OUT / "canny.jpg"), edges)
side = np.hstack([grey, edges])
cv2.imwrite(str(OUT / "before_after.jpg"), side)
print(f"Saved sobel.jpg, canny.jpg and before_after.jpg to {OUT}")
