"""
Motion detection via frame differencing + contours.

Keeps a short rolling buffer of (timestamp, gray_frame) pairs so every
new frame can be compared against the frame captured roughly
config.REFERENCE_WINDOW_SEC seconds ago, then reports how much of the
frame changed and classifies that into none / small / medium / large.
"""

import time
from collections import deque

import cv2

import config


class MotionResult:
    def __init__(self, level, motion_pct, contours, bounding_box):
        self.level = level                # "none" | "small" | "medium" | "large"
        self.motion_pct = motion_pct      # float, % of frame that changed
        self.contours = contours          # contours above MIN_CONTOUR_AREA
        self.bounding_box = bounding_box  # (x, y, w, h) union box, or None


class MotionDetector:
    def __init__(self):
        self._buffer = deque()  # (timestamp, gray_frame), oldest first

    def process(self, frame):
        now = time.time()
        gray = self._preprocess(frame)

        reference_gray = self._pop_reference(now)
        self._buffer.append((now, gray))

        if reference_gray is None:
            # Not enough history yet (first ~REFERENCE_WINDOW_SEC after start)
            return MotionResult("none", 0.0, [], None)

        diff = cv2.absdiff(reference_gray, gray)
        thresh = cv2.threshold(diff, config.DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=config.DILATE_ITERATIONS)

        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant = [c for c in contours if cv2.contourArea(c) > config.MIN_CONTOUR_AREA]

        frame_area = frame.shape[0] * frame.shape[1]
        moved_area = sum(cv2.contourArea(c) for c in significant)
        motion_pct = (moved_area / frame_area) * 100.0

        level = self._classify(motion_pct)
        bbox = self._union_box(significant)

        return MotionResult(level, motion_pct, significant, bbox)

    @staticmethod
    def _preprocess(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, config.GAUSSIAN_BLUR_KERNEL, 0)

    def _pop_reference(self, now):
        """Discard + return the newest buffered frame that is still at
        least REFERENCE_WINDOW_SEC seconds old."""
        target_time = now - config.REFERENCE_WINDOW_SEC
        reference = None
        while self._buffer and self._buffer[0][0] <= target_time:
            reference = self._buffer.popleft()
        return reference[1] if reference else None

    @staticmethod
    def _classify(pct):
        t = config.MOTION_THRESHOLDS
        if pct < t["small"]:
            return "none"
        elif pct < t["medium"]:
            return "small"
        elif pct < t["large"]:
            return "medium"
        else:
            return "large"

    @staticmethod
    def _union_box(contours):
        if not contours:
            return None
        xs, ys, xe, ye = [], [], [], []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            xs.append(x); ys.append(y); xe.append(x + w); ye.append(y + h)
        return (min(xs), min(ys), max(xe) - min(xs), max(ye) - min(ys))
