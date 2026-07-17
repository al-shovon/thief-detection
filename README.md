# Real-Time Intruder Detection with YOLOv8 + Telegram Alerts

A CPU-only Python pipeline that watches a webcam, tells humans apart from
other moving objects, and sends an instant Telegram alert - with a photo
and timestamp - the moment a person shows up.

![Python](https://img.shields.io/badge/python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-red)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-purple)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

- **Classical CV motion detection** - frame differencing + contours, no
  GPU required, tuned by percentage of frame changed rather than raw
  pixel counts.
- **Human vs. object classification** - YOLOv8n (COCO) confirms *what*
  triggered the motion before anything is saved or sent.
- **Human-only capture** - other moving objects are detected and logged
  to the console, but never saved to disk or pushed as a notification.
- **Real-time Telegram alerts** - photo + timestamp, sent on a
  background thread so a slow connection never stalls the video loop.
  Smart cooldown means one continuous presence doesn't spam your phone.
- **Fully configurable** - every threshold lives in one `config.py`.

## Demo

<p align="center">
  <img src="demo_output/img2.jpg" alt="human capture 2" width="50%" />
  <img src="demo_output/img4.png" alt="Telegram notification" width="50%" />
</p>

## Tech stack

Python 3.12 - OpenCV - Ultralytics YOLOv8 - PyTorch (CPU) - Telegram Bot API

## Project structure

```
.
├── main.py              # entry point - ties everything together
├── config.py             # every tunable setting lives here
├── motion_detector.py    # frame differencing + contour-based motion detection
├── classifier.py         # YOLOv8n human/object classification
├── frame_saver.py        # saves labelled frames + logs/events.csv
├── notifier.py            # Telegram photo notifications (background thread)
├── requirements.txt
├── .env.example           # template for your Telegram credentials
└── README.md
```

## How it works

1. **Motion detection** (`motion_detector.py`) - every frame is
   grayscaled, blurred, and compared against the frame from ~2 seconds
   ago (`config.REFERENCE_WINDOW_SEC`). The pixel difference is
   thresholded and contoured; the total contour area (as a % of the
   frame) decides the motion level: `none` / `small` / `medium` / `large`.
2. **Classification** (`classifier.py`) - only runs when the level is
   `medium` or `large`, throttled to at most once every
   `CLASSIFY_COOLDOWN_SEC` while motion continues. Uses YOLOv8n (COCO,
   CPU) to check the frame for a `person`.
3. **Saving + notifying** (`main.py`, `frame_saver.py`, `notifier.py`) -
   only if the classification result is `human`:
   - the frame is written to `captures/human_<timestamp>.jpg` and
     logged to `logs/events.csv`
   - a Telegram photo message is sent with the image and the time, on
     a background thread so a slow connection never stalls the video
     loop. The **first** human detection in a new motion event notifies
     immediately; after that, repeat notifications for the *same*
     ongoing presence are throttled to once every `NOTIFY_COOLDOWN_SEC`
     (default 10s) so you're not pinged every couple of seconds while
     someone just stands in frame. A new event (after motion has fully
     stopped and started again) always notifies immediately regardless.

   Non-human motion (a cat, curtains, headlights) is still detected and
   printed to the console for visibility, but not saved or sent. Set
   `SAVE_ONLY_HUMANS = False` in `config.py` to save everything instead
   - notifications stay human-only either way.

## Getting started

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python3 -m venv .venv
source .venv/bin/activate

# CPU-only torch + torchvision together, from the SAME index, in the
# SAME command - otherwise pip can pull in the full CUDA build, or a
# torchvision that doesn't match your torch build and breaks native
# ops like nms (see Troubleshooting below)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

First run downloads `yolov8n.pt` automatically (~6 MB).

### Telegram bot setup (one-time)

1. In Telegram, message **@BotFather** -> `/newbot` -> follow the
   prompts. You'll get a token that looks like
   `123456789:AAHk2X...` - this is `TELEGRAM_BOT_TOKEN`.
2. Get your chat ID - easiest way: message **@userinfobot** and it
   replies with your numeric ID directly. (Alternative: send any
   message to your new bot, then open
   `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and
   read `"chat":{"id": ...}` from the JSON.)
3. Copy `.env.example` to `.env` and fill in both values:
   ```bash
   cp .env.example .env
   ```
   ```
   TELEGRAM_BOT_TOKEN=123456789:AAHk2X...
   TELEGRAM_CHAT_ID=987654321
   ```
   `.env` is already in `.gitignore` - it will never get committed.
   Don't paste real tokens anywhere else, including issues or commits.

If `.env` is missing or incomplete, the program still runs and saves
images normally - it just logs that Telegram notifications are
disabled, instead of crashing.

## Usage

```bash
python main.py
```

Press `q` in the preview window to quit (or Ctrl+C in the terminal).
Set `SHOW_PREVIEW_WINDOW = False` in `config.py` if running headless.

## Configuration / tuning

All of these live in `config.py`:

| Setting | Default | What it does |
|---|---|---|
| `CAMERA_INDEX` | `1` | Which webcam to open. Check `ls /dev/video*` if it fails. |
| `MOTION_THRESHOLDS` | small 0.5% / medium 2% / large 6% | % of frame that must change to count as motion; watch the live overlay in the preview window to tune. |
| `MIN_CONTOUR_AREA` | `500` | Filters tiny noise contours before the % is computed. |
| `YOLO_CONF_THRESHOLD` | `0.45` | Minimum YOLO confidence to accept a detection; raise it if you're getting confident-but-wrong labels, lower it if real people are being missed. |
| `NOTIFY_COOLDOWN_SEC` | `10.0` | Minimum gap between repeat Telegram alerts for the same ongoing presence. |
| `CLASSIFY_COOLDOWN_SEC` | `2.0` | How often YOLO runs at most while motion continues; also the max save rate. |
| `SAVE_ONLY_HUMANS` | `True` | Set `False` to save non-human motion too (still won't notify on it). |

## Troubleshooting

**`RuntimeError: operator torchvision::nms does not exist`** - torch and
torchvision were installed as mismatched versions/builds (e.g. torch
came from the CPU-only index but torchvision got pulled from regular
PyPI as a side effect of installing `ultralytics` separately, or vice
versa). They must be installed together, from the same index, in the
same command:
```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Quick way to confirm it's fixed without waiting for the webcam to
detect motion:
```bash
python3 -c "import torch, torchvision; print(torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]), torch.tensor([0.9]), 0.5))"
```
If that runs without error, YOLO's postprocessing will too.

## Sample output

```
demo_output/img1
demo_output/img2
demo_output/img4
logs/events.csv
```

<p align="center">
  <img src="demo_output/img1.jpg" alt="human capture 1" width="32%" />
  <img src="demo_output/img2.jpg" alt="human capture 2" width="32%" />
  <img src="demo_output/img4.png" alt="Telegram notification" width="32%" />
</p>


Plus a Telegram message with the same photo and a caption like:
```
Human detected
Time: 2026-07-15 14:32:10
Confidence: 0.87
```

## Roadmap

- WhatsApp and/or email as additional notification channels.
- ROI-padded classification and a confidence-confirmation step to cut
  down on false-positive "human" detections.
- Optional duration-based rule (only notify once a human has been
  present continuously for N seconds) for spaces where instant alerts
  are too trigger-happy.

## License

Released under the [MIT License](LICENSE).

## Acknowledgments

Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
and [OpenCV](https://opencv.org/).
