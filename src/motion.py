import argparse
import csv
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class Detector:
    def __init__(self, mode="background", threshold=25, area=500):
        if not 1 <= threshold <= 255 or area < 1:
            raise ValueError("Threshold must be 1..255 and area must be positive")
        if mode not in ("background", "difference"):
            raise ValueError("Invalid detection mode")
        self.mode = mode
        self.threshold = threshold
        self.area = area
        self.reference = None
        self.kernel = np.ones((3, 3), np.uint8)

    def adjust(self, step: int) -> None:
        self.threshold = min(255, max(1, self.threshold - step))

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        if self.reference is None or self.reference.shape != gray.shape:
            self.reference = gray.astype(np.float32)
            return []
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.reference))
        # AD: compare before updating, so the current frame cannot mask itself.
        if self.mode == "difference":
            self.reference = gray.astype(np.float32)
        else:
            cv2.accumulateWeighted(gray, self.reference, 0.01)
        mask = cv2.compare(diff, self.threshold, cv2.CMP_GE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in contours
                if cv2.contourArea(c) >= self.area]


class Events:
    def __init__(self, stream):
        self.stream = stream
        self.writer = csv.writer(stream)
        self.writer.writerow(["first_frame", "last_frame", "start_s", "end_s"])
        self.start = None

    def update(self, active: bool, index: int, seconds: float) -> None:
        if active and self.start is None:
            self.start = index, seconds
        if not active and self.start is not None:
            first, timestamp = self.start
            self.writer.writerow([first, index - 1, f"{timestamp:.3f}",
                                  f"{seconds:.3f}"])
            self.stream.flush()
            self.start = None


def annotate(frame, boxes, fps: float, detector: Detector) -> None:
    for x, y, w, h in boxes:
        cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), (0, 210, 0), 2)
    state = "Motion Detected" if boxes else "No Motion"
    lines = [f"FPS {fps:.1f}   {state}",
             f"{detector.mode}   threshold {detector.threshold}"]
    for i, line in enumerate(lines):
        position = (10, 23 + i * 23)
        for color, width in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, width, cv2.LINE_AA)


def save_frame(frame, path: Path) -> None:
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("PNG encoding failed")
    with path.open("xb") as output:
        output.write(encoded.tobytes())


def run(args) -> None:
    detector = Detector(args.mode, args.threshold, args.area)
    with ExitStack() as stack:
        capture = cv2.VideoCapture(args.video or args.camera)
        stack.callback(capture.release)
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
        ok, frame = capture.read()
        if not ok:
            raise OSError("Cannot read input")
        rate = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            rate = 30
        events = None
        if args.events:
            stream = stack.enter_context(args.events.open("x", newline=""))
            events = Events(stream)
        started = time.perf_counter()
        index = active = 0
        try:
            while ok:
                tick = time.perf_counter()
                elapsed = tick - started
                seconds = index / rate if args.video else elapsed
                boxes = detector.detect(frame)
                if events:
                    events.update(bool(boxes), index, seconds)
                active += bool(boxes)
                fps = index / elapsed if index and elapsed else 0
                annotate(frame, boxes, fps, detector)
                index += 1
                if args.snapshot and boxes and active == 1:
                    save_frame(frame, args.snapshot)
                if not args.headless:
                    cv2.imshow("Motion Detector", frame)
                    wait = 1 / rate - (time.perf_counter() - tick)
                    key = cv2.waitKey(max(1, int(wait * 1000)) if args.video
                                      else 1) & 255
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if key in (ord("s"), ord("S")):
                        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                        save_frame(frame, Path(f"capture-{stamp}.png"))
                    if key in (ord("+"), ord("="), ord("-")):
                        detector.adjust(-5 if key == ord("-") else 5)
                ok, frame = capture.read()
        finally:
            if events:
                end = index / rate if args.video else time.perf_counter() - started
                events.update(False, index, end)
        print(f"Frames: {index} | Motion: {active}")


def main():
    parser = argparse.ArgumentParser(description="Detect fixed-camera motion")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video")
    source.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mode", choices=["difference", "background"],
                        default="background")
    parser.add_argument("--threshold", type=int, default=25)
    parser.add_argument("--area", type=int, default=500)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--snapshot", type=Path, help="First motion frame as PNG")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.snapshot and args.snapshot.suffix.lower() != ".png":
        parser.error("Use a PNG snapshot path")
    try:
        run(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
