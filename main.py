"""
Thief / intruder detection system - phase 2 (human-only + Telegram).

Per frame:
  1. Grab a frame from the webcam.
  2. MotionDetector compares it to the frame from ~2 seconds ago and
     reports a level: none / small / medium / large.
  3. On medium/large motion, classify the frame with YOLOv8n
     (throttled by CLASSIFY_COOLDOWN_SEC so it isn't run every frame).
  4. If the result is "human" (or if config.SAVE_ONLY_HUMANS is False,
     for anything at all):
       - save the frame + append a row to logs/events.csv
       - if it's a human: send a Telegram photo notification with the
         timestamp, in real time, on a background thread (throttled
         separately by NOTIFY_COOLDOWN_SEC so a person standing in
         frame doesn't trigger a notification every couple of seconds
         - the first detection in a new event always fires immediately)
  With the default SAVE_ONLY_HUMANS = True, non-human motion (a cat, a
  swaying curtain, etc.) is still detected and printed to the console,
  but not saved or notified.

Run:    python main.py
Quit:   press 'q' in the preview window, or Ctrl+C in the terminal
"""

import time
from datetime import datetime

import cv2

import config
from classifier import ObjectClassifier
from frame_saver import FrameSaver
from motion_detector import MotionDetector
from notifier import TelegramNotifier


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {config.CAMERA_INDEX}. "
            "Try a different CAMERA_INDEX in config.py, or check `ls /dev/video*`."
        )

    detector = MotionDetector()
    classifier = ObjectClassifier()
    saver = FrameSaver()
    notifier = TelegramNotifier()

    last_classify_time = 0.0
    last_notify_time = 0.0
    last_motion_time = 0.0
    event_active = False
    event_start_time = None

    print("Thief detection running. Press 'q' in the preview window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed, retrying...")
                time.sleep(0.1)
                continue

            result = detector.process(frame)
            now = time.time()
            triggering = result.level in ("medium", "large")

            if triggering:
                last_motion_time = now
                if not event_active:
                    event_active = True
                    event_start_time = now
                    last_notify_time = 0.0  # let a new event notify immediately

                if now - last_classify_time >= config.CLASSIFY_COOLDOWN_SEC:
                    label, confidence = classifier.classify(frame)
                    last_classify_time = now
                    elapsed = now - event_start_time
                    is_human = label == "human"
                    should_save = is_human or not config.SAVE_ONLY_HUMANS

                    if should_save:
                        path = saver.save(frame, label, confidence, result.level, result.motion_pct)
                        print(f"[{time.strftime('%H:%M:%S')}] {label} detected "
                              f"({result.level}, {result.motion_pct:.1f}% of frame, "
                              f"event running {elapsed:.1f}s) -> saved {path}")

                        # Notifications are always human-only, even if
                        # SAVE_ONLY_HUMANS is False and other objects get saved.
                        if is_human and now - last_notify_time >= config.NOTIFY_COOLDOWN_SEC:
                            notifier.notify_async(path, timestamp=datetime.now(), confidence=confidence)
                            last_notify_time = now
                    else:
                        print(f"[{time.strftime('%H:%M:%S')}] {label} detected "
                              f"({result.level}, {result.motion_pct:.1f}% of frame) "
                              f"- not human, not saved")
            else:
                if event_active and (now - last_motion_time) > config.MOTION_END_GRACE_SEC:
                    duration = last_motion_time - event_start_time
                    print(f"[{time.strftime('%H:%M:%S')}] motion event ended (lasted {duration:.1f}s)")
                    event_active = False
                    event_start_time = None

            if config.SHOW_PREVIEW_WINDOW:
                display = frame.copy()
                if result.bounding_box:
                    x, y, w, h = result.bounding_box
                    cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(display, f"motion: {result.level} ({result.motion_pct:.1f}%)",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("Thief Detection - debug preview", display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
