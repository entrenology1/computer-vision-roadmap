"""
Project 8: Track and count people walking through a street video.

Detection finds people in one frame. Tracking gives each person an ID
that stays the same from frame to frame, so you can count them and
draw the path each one walks. The video downloads automatically (8 MB).

Run:  python 08_tracking/track.py
"""
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
VIDEO = HERE / "vtest.avi"
URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"

if not VIDEO.exists():
    print("Downloading the sample street video from the OpenCV repository...")
    urllib.request.urlretrieve(URL, VIDEO)

model = YOLO("yolo26n.pt")
cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
width, height = int(cap.get(3)), int(cap.get(4))
writer = cv2.VideoWriter(str(OUT / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

LINE_Y = height // 2                 # an imaginary line across the street
paths = defaultdict(list)            # track ID -> list of foot positions
crossed = set()                      # IDs that have crossed the line
last_frame = None

while True:
    ok, frame = cap.read()
    if not ok:
        break
    # persist=True keeps the same IDs between frames; classes=[0] means "person" in COCO.
    result = model.track(frame, persist=True, classes=[0], conf=0.35, verbose=False)[0]
    if result.boxes.id is not None:
        for (x1, y1, x2, y2), tid in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist()):
            foot = (int((x1 + x2) / 2), int(y2))
            if paths[tid] and (paths[tid][-1][1] - LINE_Y) * (foot[1] - LINE_Y) < 0:
                crossed.add(tid)     # the foot moved from one side of the line to the other
            paths[tid].append(foot)
    annotated = result.plot()
    cv2.line(annotated, (0, LINE_Y), (width, LINE_Y), (255, 255, 255), 2)
    cv2.putText(annotated, f"crossed: {len(crossed)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    writer.write(annotated)
    last_frame = frame

writer.release()
long_tracks = {t: p for t, p in paths.items() if len(p) >= int(fps)}  # seen for at least 1 second
print(f"Frames: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} at {fps:.0f} fps")
print(f"Tracks longer than 1 second: {len(long_tracks)} (one person can get a new ID after being hidden)")
print(f"Track IDs that crossed the middle line: {len(crossed)}")

# Draw every walking path on the last frame.
canvas = last_frame.copy()
for path in long_tracks.values():
    cv2.polylines(canvas, [np.array(path, np.int32)], False, (255, 255, 255), 2)
cv2.line(canvas, (0, LINE_Y), (width, LINE_Y), (0, 0, 255), 2)
cv2.imwrite(str(OUT / "paths.jpg"), canvas)
print(f"Saved tracked.mp4 and paths.jpg to {OUT}")
