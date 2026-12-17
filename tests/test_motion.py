import csv
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from demo import generate
from src.motion import Detector, Events, save_frame

ROOT = Path(__file__).resolve().parents[1]


class MotionTests(unittest.TestCase):
    def test_reference(self):
        for mode in ("difference", "background"):
            detector = Detector(mode)
            frame = np.zeros((150, 200, 3), np.uint8)
            self.assertFalse(detector.detect(frame))
            frame[50:100, 50:100] = 255
            self.assertTrue(detector.detect(frame))
            self.assertEqual(bool(detector.detect(frame)), mode == "background")
            self.assertFalse(detector.detect(frame[:80]))

    def test_sensitivity(self):
        detector = Detector()
        detector.adjust(5)
        self.assertEqual(detector.threshold, 20)
        detector.adjust(500)
        self.assertEqual(detector.threshold, 1)
        detector.adjust(-500)
        self.assertEqual(detector.threshold, 255)
        with self.assertRaises(ValueError):
            Detector(area=0)

    def test_event_end(self):
        output = io.StringIO()
        events = Events(output)
        for i, state in enumerate([False, True, True, False, True, False]):
            events.update(state, i, i / 10)
        rows = list(csv.reader(io.StringIO(output.getvalue())))
        self.assertEqual(rows[1:], [["1", "2", "0.100", "0.300"],
                                    ["4", "4", "0.400", "0.500"]])

    def test_video_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "input.avi"
            generate(video)
            for mode, last in [("background", 99), ("difference", 100)]:
                log = video.with_name(mode + ".csv")
                image = video.with_name(mode + ".png")
                subprocess.run([sys.executable, ROOT / "src/motion.py",
                                "--video", video, "--mode", mode, "--headless",
                                "--snapshot", image, "--events", log], check=True)
                with log.open(newline="") as file:
                    rows = list(csv.reader(file))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[1][:2], ["20", str(last)])
                frame = cv2.imread(str(image))
                self.assertEqual(frame.shape, (360, 640, 3))
                with self.assertRaises(FileExistsError):
                    save_frame(frame, image)
