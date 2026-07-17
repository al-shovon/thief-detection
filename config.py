"""
Central configuration for the thief/intruder detection system.
Tune these values to match your camera, room, and how sensitive you
want detection to be. Everything else imports from here so you only
need to change numbers in one place.
"""

import os

from dotenv import load_dotenv

load_dotenv()  # reads TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID from a local .env file

# ---------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------
CAMERA_INDEX = 0          # Logitech C270 is usually /dev/video1 on your
                           # setup; change to 0 if it doesn't open, or
                           # check with `ls /dev/video*`.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------------------------------------------------------------------
# Motion detection
# ---------------------------------------------------------------------
# Every incoming frame is compared against the frame that was captured
# ~REFERENCE_WINDOW_SEC seconds ago (your spec: "difference between two
# frames within two seconds").
REFERENCE_WINDOW_SEC = 2.0

GAUSSIAN_BLUR_KERNEL = (21, 21)   # smooths sensor noise before diffing
DIFF_THRESHOLD = 25               # pixel intensity delta to count as "changed"
DILATE_ITERATIONS = 2             # closes small gaps in the motion mask
MIN_CONTOUR_AREA = 500            # ignore contours smaller than this (px^2)

# Motion "size" bands, given as the % of the frame that changed.
# Each value is the LOWER bound of that band.
#   < small             -> "none"    (noise, ignored)
#   small  .. medium     -> "small"   (ignored, not saved)
#   medium .. large       -> "medium"  (saved)
#   >= large              -> "large"   (saved)
MOTION_THRESHOLDS = {
    "small": 0.5,
    "medium": 2.0,
    "large": 6.0,
}

# ---------------------------------------------------------------------
# Classification (person vs. other object) - YOLOv8n, CPU
# ---------------------------------------------------------------------
YOLO_MODEL_PATH = "yolov8n.pt"   # auto-downloaded by ultralytics on first run
YOLO_CONF_THRESHOLD = 0.45
PERSON_CLASS_NAME = "person"

# ---------------------------------------------------------------------
# Saving / event behaviour
# ---------------------------------------------------------------------
CAPTURES_DIR = "captures"
LOG_FILE = os.path.join("logs", "events.csv")

# Only frames classified as "human" get saved (and notified on) - motion
# from other objects is detected but no longer written to disk.
SAVE_ONLY_HUMANS = True

# Minimum gap between two classification attempts while motion is
# ongoing, so YOLO doesn't run on every single frame. Renamed from
# SAVE_COOLDOWN_SEC now that saving is conditional on the result.
CLASSIFY_COOLDOWN_SEC = 2.0

# If motion drops below "medium" for longer than this, the event is
# considered finished (short pauses inside one event are tolerated).
MOTION_END_GRACE_SEC = 1.5

# ---------------------------------------------------------------------
# Telegram notifications
# ---------------------------------------------------------------------
# Set these in a .env file next to this project (see .env.example) -
# never hardcode real credentials here, especially if this repo goes
# up on GitHub.
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# Minimum gap between two Telegram notifications. Without this, a
# person standing in frame for a minute would ping your phone every
# time CLASSIFY_COOLDOWN_SEC ticks over. The first human detection in
# a *new* motion event always notifies immediately regardless of this
# value - it only throttles repeat alerts for the same ongoing event.
NOTIFY_COOLDOWN_SEC = 10.0

# ---------------------------------------------------------------------
# Debug
# ---------------------------------------------------------------------
SHOW_PREVIEW_WINDOW = True   # set False when running headless (e.g. SSH)
