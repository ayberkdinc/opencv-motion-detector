# OpenCV Motion Detector

## Overview

Compare consecutive-frame differencing with a running background on a webcam or video file.

## Features

Green motion boxes, average playback FPS, live sensitivity controls, PNG snapshots and CSV event intervals.

## Technologies

Python 3.14, OpenCV and NumPy.

## Installation

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
```

## Usage

```powershell
& $py src/motion.py --camera 0
& $py demo.py
& $py src/motion.py --video demo.avi --events events.csv
& $py src/motion.py --video demo.avi --mode difference --headless --snapshot first.png
```

Use Q or Esc to quit, S to save a frame, + to increase sensitivity and - to reduce it. Choose new output filenames. The demo generator comes from the earlier [Motion Detection project](https://github.com/ayberkdinc/motion-detection) to keep comparisons reproducible.

## How it works

Gaussian smoothing reduces noise. Each grayscale frame is compared with the previous frame or a background updated at 1% per frame. Thresholding and morphological filtering isolate contours. Tune the intensity cutoff with `--threshold` and the minimum contour area with `--area`.

Each uninterrupted sequence of positive frames produces one CSV row. Frame indices are inclusive and zero-based. Times are relative to the input and the end time is exclusive.

## Screenshots

![First positive frame from the sample video](screenshots/motion.png)

## Limitations

In the 120-frame demo, background subtraction marks frames 20–99. Frame differencing also marks frame 100 because the object disappears. Both methods react to camera shake and lighting changes. The integration test uses a generated video and does not test webcam hardware.

## License

MIT. See [LICENSE](LICENSE).
