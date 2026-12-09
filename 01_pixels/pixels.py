"""
Project 1: An image is just a grid of numbers.

You will load a photo, read single pixels, crop it with array slicing,
and turn it grey with the same formula a camera chip uses.

Run:  python 01_pixels/pixels.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# 1. Load the photo. OpenCV gives back a NumPy array.
img = cv2.imread(str(ROOT / "data" / "fruits.jpg"))
height, width, channels = img.shape
print(f"Size: {width} x {height} pixels, {channels} colour channels")
print(f"Total numbers in this image: {img.size:,}")

# 2. Read one pixel. OpenCV stores colours as Blue, Green, Red (not RGB!).
b, g, r = img[100, 200]
print(f"Pixel at row 100, column 200 -> R={r}, G={g}, B={b}")

# 3. Crop = array slicing. Rows first, then columns.
crop = img[150:350, 150:400]
cv2.imwrite(str(OUT / "crop.jpg"), crop)

# 4. Grey by hand with the standard weights (ITU-R BT.601).
#    Our eyes are most sensitive to green, so green counts the most.
grey_manual = (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 0])
grey_manual = grey_manual.round().astype(np.uint8)

# 5. Compare with OpenCV's built-in conversion.
grey_cv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
diff = np.abs(grey_manual.astype(int) - grey_cv.astype(int)).max()
print(f"Biggest difference between our grey and OpenCV's grey: {diff} (out of 255)")

cv2.imwrite(str(OUT / "grey.jpg"), grey_manual)

# 6. Make it brighter by adding to every number at once, without overflowing past 255.
brighter = cv2.add(img, np.full(img.shape, 60, dtype=np.uint8))
cv2.imwrite(str(OUT / "brighter.jpg"), brighter)
print(f"Saved crop.jpg, grey.jpg and brighter.jpg to {OUT}")
