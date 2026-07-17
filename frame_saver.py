"""
Saves a triggered frame to disk with a filename that encodes the
detected type and time, and appends a row to logs/events.csv.
"""

import csv
import os
from datetime import datetime

import cv2

import config


class FrameSaver:
    def __init__(self):
        os.makedirs(config.CAPTURES_DIR, exist_ok=True)
        log_dir = os.path.dirname(config.LOG_FILE)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self._ensure_log_header()

    def _ensure_log_header(self):
        if not os.path.exists(config.LOG_FILE):
            with open(config.LOG_FILE, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "label", "confidence", "motion_level", "motion_pct", "filename"]
                )

    def save(self, frame, label, confidence, motion_level, motion_pct):
        now = datetime.now()
        timestamp_str = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]  # trim to milliseconds
        safe_label = label.replace(" ", "_")
        filename = f"{safe_label}_{timestamp_str}.jpg"
        filepath = os.path.join(config.CAPTURES_DIR, filename)

        cv2.imwrite(filepath, frame)

        with open(config.LOG_FILE, "a", newline="") as f:
            csv.writer(f).writerow([
                now.isoformat(timespec="seconds"),
                label,
                f"{confidence:.2f}",
                motion_level,
                f"{motion_pct:.2f}",
                filename,
            ])

        return filepath
