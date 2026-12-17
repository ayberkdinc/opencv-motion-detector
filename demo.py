from pathlib import Path

import cv2
import numpy as np


def generate(path):
    with path.open("xb"):
        pass
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 360))
    try:
        if not writer.isOpened():
            raise OSError("MJPG video output is unavailable.")
        for i in range(120):
            frame = np.full((360, 640, 3), 36, np.uint8)
            for y in (120, 240):
                cv2.line(frame, (0, y), (639, y), (95, 95, 95), 2)
            if 20 <= i < 100:
                x = 12 + 7 * (i - 20)
                cv2.rectangle(frame, (x, 155), (x + 60, 205), (200, 190, 160), -1)
            writer.write(frame)
    finally:
        writer.release()


if __name__ == "__main__":
    generate(Path("demo.avi"))
