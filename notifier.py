"""
Sends a Telegram photo notification when a human is detected.

The actual HTTP call runs on a background thread (same pattern as the
threaded TTS in your navigation project) so a slow or flaky connection
never stalls the video capture loop.
"""

import threading

import requests

import config

TELEGRAM_API_URL = "https://api.telegram.org/bot{token}/sendPhoto"


class TelegramNotifier:
    def __init__(self, bot_token=None, chat_id=None):
        self.bot_token = bot_token or config.TELEGRAM_BOT_TOKEN
        self.chat_id = chat_id or config.TELEGRAM_CHAT_ID
        self.enabled = bool(self.bot_token and self.chat_id)
        if not self.enabled:
            print("[notifier] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set "
                  "(check your .env file) - Telegram notifications are disabled.")

    def notify_async(self, image_path, timestamp, confidence=None):
        """Fire-and-forget: returns immediately, sends on a background thread."""
        if not self.enabled:
            return
        threading.Thread(
            target=self._send, args=(image_path, timestamp, confidence), daemon=True
        ).start()

    def _send(self, image_path, timestamp, confidence):
        caption = f"Human detected\nTime: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
        if confidence is not None:
            caption += f"\nConfidence: {confidence:.2f}"

        url = TELEGRAM_API_URL.format(token=self.bot_token)
        try:
            with open(image_path, "rb") as photo:
                resp = requests.post(
                    url,
                    data={"chat_id": self.chat_id, "caption": caption},
                    files={"photo": photo},
                    timeout=15,
                )
            if resp.status_code == 200:
                print(f"[notifier] Telegram notification sent for {image_path}")
            else:
                print(f"[notifier] Telegram send failed ({resp.status_code}): {resp.text}")
        except requests.RequestException as e:
            print(f"[notifier] Telegram send error: {e}")
