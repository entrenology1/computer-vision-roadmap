"""
Project 7: Detect 80 kinds of objects with a pretrained YOLO model.

YOLO26n was trained on COCO (80 everyday object classes). It looks at the
whole image once and returns a box, a class and a confidence for each object.
The model file downloads automatically the first time (about 5 MB).

Run on a photo:   python 07_yolo_detection/detect.py
Run on a webcam:  python 07_yolo_detection/detect.py --webcam
"""
import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
SAMPLE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/bus.jpg"

parser = argparse.ArgumentParser()
parser.add_argument("--source", default=SAMPLE, help="image path or URL")
parser.add_argument("--webcam", action="store_true", help="use camera 0 live (press q to quit)")
parser.add_argument("--conf", type=float, default=0.4, help="minimum confidence, 0 to 1")
args = parser.parse_args()

model = YOLO("yolo26n.pt")  # n = nano, the smallest and fastest version

if args.webcam:
    # Live mode: draws boxes on every frame in a window.
    model.predict(source=0, show=True, conf=args.conf)
else:
    result = model.predict(source=args.source, conf=args.conf, verbose=False)[0]
    names = [result.names[int(c)] for c in result.boxes.cls]
    print(f"Found {len(names)} objects in {result.speed['inference']:.0f} ms:")
    for name, n in Counter(names).most_common():
        print(f"  {n} x {name}")
    for box, name, conf in zip(result.boxes.xyxy.tolist(), names, result.boxes.conf.tolist()):
        x1, y1, x2, y2 = (round(v) for v in box)
        print(f"  {name:<8} {conf:.0%}  box from ({x1}, {y1}) to ({x2}, {y2})")
    result.save(filename=str(OUT / "detected.jpg"))
    print(f"Saved detected.jpg to {OUT}")
