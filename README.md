# Computer Vision Roadmap: 8 Tested Projects

The code that goes with the **Computer Vision Roadmap** from [@entrenology](https://instagram.com/entrenology).
Eight small projects take you from "an image is a grid of numbers" to detecting 80 kinds of objects with YOLO and tracking people through a video.
Every script runs on a normal laptop, without a GPU, and prints exactly what it found.

![YOLO detection example](docs/yolo.jpg)

## Free guide

The full 60-day plan is in [The-Computer-Vision-Roadmap-Guide.pdf](The-Computer-Vision-Roadmap-Guide.pdf): 8 pages, every stage explained step by step, with the books and links behind it.

## Setup (about 5 minutes)

```bash
git clone https://github.com/entrenology1/computer-vision-roadmap.git
cd computer-vision-roadmap
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer. Each project saves its pictures into its own `output/` folder.

## The projects

| # | Project | What you learn | Run |
|---|---|---|---|
| 1 | Pixels | An image is a NumPy array: read pixels, crop, grey by hand | `python 01_pixels/pixels.py` |
| 2 | Filters and edges | Blur, Sobel gradients and Canny edges | `python 02_filters_edges/edges.py` |
| 3 | Count objects | Hough circles plus HSV colour to count and name sweets | `python 03_count_objects/count.py` |
| 4 | Find an object | ORB keypoints, matching and a homography | `python 04_find_object/find_object.py` |
| 5 | Camera calibration | Measure focal length and lens distortion with a chessboard | `python 05_camera_calibration/calibrate.py` |
| 6 | Your first CNN | Train a convolutional network on handwritten digits | `python 06_cnn_digits/train_cnn.py` |
| 7 | YOLO detection | Detect 80 COCO classes in a photo or live webcam | `python 07_yolo_detection/detect.py` |
| 8 | Tracking | Give every person an ID, draw their paths and count line crossings | `python 08_tracking/track.py` |

### What you should see

These are the real outputs from our test run:

- **Project 1:** `Size: 512 x 480 pixels, 3 colour channels` and our hand-made grey differs from OpenCV's by at most 1 out of 255.
- **Project 2:** Canny marks about 7.5% of the building photo as edges.
- **Project 3:** `Found 12 sweets`: 4 red, 3 blue, 2 orange, 2 green, 1 brown.
- **Project 4:** 40 matches agree on one position, and the box is outlined in the scene.
- **Project 5:** the chessboard is found in 13 of 13 photos, with a reprojection error of about 0.41 pixels.
- **Project 6:** the CNN reaches about 97% accuracy on 360 digits it has never seen.
- **Project 7:** YOLO26n finds 4 people and 1 bus in the sample photo.
- **Project 8:** 795 frames of a street video, 38 tracks longer than one second and 15 line crossings. One person can get a new ID after walking behind something, which is the main problem real tracking systems work on.

| Edges | Counting | Finding |
|---|---|---|
| ![](docs/edges.jpg) | ![](docs/counted.jpg) | ![](docs/found.jpg) |

## Where to go next

- **Books:** *Computer Vision: Algorithms and Applications* by Richard Szeliski (free draft at [szeliski.org/Book](https://szeliski.org/Book)) and *Foundations of Computer Vision* by Torralba, Isola and Freeman (free at [visionbook.mit.edu](https://visionbook.mit.edu)).
- **Course:** Stanford CS231n notes at [cs231n.github.io](https://cs231n.github.io).
- **Docs:** [OpenCV Python tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html) and [Ultralytics YOLO docs](https://docs.ultralytics.com).

## Credits

Sample images in `data/` come from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data) (Apache 2.0).
The YOLO sample photo and model weights are downloaded from [Ultralytics](https://github.com/ultralytics/assets) when you run Projects 7 and 8, and the street video comes from the OpenCV samples.

MIT License. Built by [@entrenology](https://instagram.com/entrenology).
