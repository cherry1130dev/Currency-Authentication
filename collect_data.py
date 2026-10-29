"""
Interactive Dataset Collection Helper.
Captures and labels currency notes directly from the camera feed (laptop webcam or ESP32-CAM).
Key Controls:
  [1] - Save as Rs. 10
  [2] - Save as Rs. 20
  [3] - Save as Rs. 50
  [4] - Save as Rs. 100
  [5] - Save as Rs. 200
  [6] - Save as Rs. 500
  [7] - Save as Rs. 2000
  [0] or [F] - Save as FAKE note
  [B] - Burst capture (5 rapid images)
  [Q] / [ESC] - Quit
"""

import os
import time
import glob
import logging
import argparse
from typing import Dict
import cv2

from config import AppConfig, DEFAULT_CONFIG, GENUINE_DIR, FAKE_DIR, DENOMINATIONS
from capture import UnifiedCapture
from preprocess import NotePreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CollectData")

KEY_TO_DENOM = {
    ord('1'): "10",
    ord('2'): "20",
    ord('3'): "50",
    ord('4'): "100",
    ord('5'): "200",
    ord('6'): "500",
    ord('7'): "2000",
    ord('0'): "fake",
    ord('f'): "fake",
    ord('F'): "fake",
}


def count_existing_samples() -> Dict[str, int]:
    """Counts number of captured images in each dataset folder."""
    counts = {}
    for d in DENOMINATIONS:
        folder = os.path.join(GENUINE_DIR, d)
        counts[d] = len(glob.glob(os.path.join(folder, "*.*")))
    counts["fake"] = len(glob.glob(os.path.join(FAKE_DIR, "*.*")))
    return counts


def save_sample(image, category: str) -> str:
    """Saves rectified note image with a unique timestamped filename."""
    timestamp = int(time.time() * 1000)
    if category == "fake":
        folder = FAKE_DIR
        prefix = "fake"
    else:
        folder = os.path.join(GENUINE_DIR, category)
        prefix = f"rs_{category}"

    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f"{prefix}_{timestamp}.jpg")
    cv2.imwrite(filename, image)
    logger.info("Saved: %s", filename)
    return filename


def run_collection(source: str = "laptop", url: str = None):
    cfg = AppConfig(source=source)
    if url:
        cfg.esp32_stream_url = url

    cap = UnifiedCapture(cfg)
    preprocessor = NotePreprocessor(cfg)

    counts = count_existing_samples()
    burst_mode = False
    burst_remaining = 0
    burst_category = ""
    last_saved_msg = "Ready. Place note in view."
    last_saved_time = 0.0

    print("=" * 60)
    print("  DATASET COLLECTION HELPER")
    print("  Hold note under camera and press:")
    print("    1-7: Label genuine denomination (10, 20, 50, 100, 200, 500, 2000)")
    print("    0 / F: Label as FAKE note")
    print("    B: Burst capture (5 shots)")
    print("    Q: Exit")
    print("=" * 60)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                cv2.imshow("Dataset Collector", frame)
                if cv2.waitKey(30) & 0xFF in (ord('q'), 27):
                    break
                continue

            h, w = frame.shape[:2]
            res = preprocessor.detect_and_warp(frame)
            warped = res.warped_image

            # Draw note contour or target box on frame
            if res.contour_points is not None:
                box_color = (0, 255, 0) if res.is_detected else (0, 165, 255)
                pts = res.contour_points.reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=True, color=box_color, thickness=2)

            # Overlay Canonical Thumbnail in top-right
            th_w, th_h = 220, 100
            thumb = cv2.resize(warped, (th_w, th_h))
            frame[15:15+th_h, w - th_w - 15:w - 15] = thumb
            cv2.rectangle(frame, (w - th_w - 15, 15), (w - 15, 15 + th_h), (255, 255, 255), 1)
            cv2.putText(frame, "CANONICAL WARP", (w - th_w - 10, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            # Draw HUD panel at bottom
            hud_h = 100
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h - hud_h), (w, h), (20, 20, 25), -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            # Display instruction text
            cv2.putText(frame, "KEYS: [1]=10  [2]=20  [3]=50  [4]=100  [5]=200  [6]=500  [7]=2000  [0/F]=FAKE  [Q]=QUIT",
                        (15, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

            # Display counts summary
            counts_str = f"Samples -> 10:{counts['10']} | 20:{counts['20']} | 50:{counts['50']} | 100:{counts['100']} | 200:{counts['200']} | 500:{counts['500']} | 2000:{counts['2000']} | FAKE:{counts['fake']}"
            cv2.putText(frame, counts_str, (15, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 150), 1)

            # Status message
            msg_color = (0, 255, 255) if (time.time() - last_saved_time) < 2.0 else (180, 180, 180)
            cv2.putText(frame, last_saved_msg, (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, msg_color, 1)

            cv2.imshow("Dataset Collector", frame)
            key = cv2.waitKey(30) & 0xFF

            if key in (ord('q'), 27):
                break

            # Handle burst capture execution
            if burst_mode and burst_remaining > 0:
                save_sample(warped, burst_category)
                counts[burst_category] += 1
                burst_remaining -= 1
                last_saved_msg = f"Burst {5 - burst_remaining}/5 saved to {burst_category}!"
                last_saved_time = time.time()
                time.sleep(0.08)
                if burst_remaining == 0:
                    burst_mode = False

            # Handle keypress capture
            if key in KEY_TO_DENOM:
                category = KEY_TO_DENOM[key]
                save_sample(warped, category)
                counts[category] += 1
                last_saved_msg = f"Saved 1 sample to [{category.upper()}]! Total: {counts[category]}"
                last_saved_time = time.time()

            elif key in (ord('b'), ord('B')):
                # Prompt user for which category to burst
                last_saved_msg = "Press category key (1-7, 0) to burst 5 photos..."
                last_saved_time = time.time()
                burst_mode = True
                burst_remaining = 5
                burst_category = "500"  # default if not pressed
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Currency Dataset Collection Tool")
    parser.add_argument("--source", default="laptop", choices=["laptop", "esp32"])
    parser.add_argument("--url", default=None, help="ESP32-CAM stream URL")
    args = parser.parse_args()
    run_collection(args.source, args.url)
