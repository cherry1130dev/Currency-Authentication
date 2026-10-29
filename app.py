"""
Main Real-Time Application Loop for AI-Based Smart Currency Authentication & Metal Detection System.

Usage:
  python app.py --source laptop
  python app.py --source esp32 --url http://192.168.1.100:81/stream
  python app.py --source esp32 --url http://192.168.1.100:81/stream --metal-url http://192.168.1.100/metal
"""

import os
import csv
import time
import datetime
import logging
import argparse
from typing import Optional
import cv2
import numpy as np

from config import AppConfig, DEFAULT_CONFIG, LOGS_DIR
from capture import UnifiedCapture
from preprocess import NotePreprocessor, DetectionResult
from predict import HybridCurrencyPredictor, PredictionResult
from voice import VoiceAssistant
from metal_detector import MetalDetectorClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("App")


class CurrencyAuthenticatorApp:
    """
    Main application orchestrator coordinating video capture, image rectification,
    hybrid inference, hardware metal telemetry, HUD rendering, and voice feedback.
    """

    def __init__(self, config: AppConfig):
        self.config = config

        logger.info("Initializing Video Capture (%s)...", self.config.source)
        self.capture = UnifiedCapture(self.config)

        logger.info("Initializing Preprocessor...")
        self.preprocessor = NotePreprocessor(self.config)

        logger.info("Initializing Hybrid Predictor...")
        self.predictor = HybridCurrencyPredictor(self.config)

        logger.info("Initializing Voice Assistant...")
        self.voice = VoiceAssistant(self.config)

        logger.info("Initializing Metal Detector Sensor Client...")
        self.metal_client = MetalDetectorClient(self.config)

        # Logging CSV setup
        self.log_file = self.config.log_file
        self._init_csv_log()

        # Telemetry and state trackers
        self.fps = 0.0
        self._frame_count = 0
        self._fps_start_time = time.time()
        self.debug_mode = False
        self._last_logged_time = 0.0
        self._last_logged_verdict = ""

    def _init_csv_log(self):
        """Initializes the CSV output file with standard column headers."""
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Source", "Denomination", "Verdict",
                    "Confidence", "Thread_Status", "Sharpness_Status",
                    "Watermark_Status", "Color_Score", "Metal_Detected"
                ])

    def log_result(self, pred: PredictionResult, metal_detected: bool):
        """Logs authenticated event to CSV with debouncing."""
        now = time.time()
        # Log when verdict changes or after 3 seconds of sustained detection
        if (now - self._last_logged_time > 3.0) or (pred.verdict != self._last_logged_verdict):
            self._last_logged_time = now
            self._last_logged_verdict = pred.verdict

            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                with open(self.log_file, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        timestamp,
                        self.config.source,
                        f"Rs.{pred.denomination}",
                        pred.verdict,
                        f"{pred.confidence * 100:.2f}%",
                        pred.thread_status,
                        pred.sharpness_status,
                        pred.watermark_status,
                        f"{pred.color_score:.2f}",
                        metal_detected
                    ])
            except Exception as e:
                logger.error("Failed to write to CSV log: %s", e)

    def draw_hud(self, frame: np.ndarray, det: DetectionResult, pred: PredictionResult, metal_detected: bool) -> np.ndarray:
        """
        Renders a state-of-the-art heads-up display overlay on top of the live camera feed.
        """
        h, w = frame.shape[:2]
        canvas = frame.copy()

        # 1. Top Status Banner
        banner_h = 50
        banner_overlay = canvas.copy()
        cv2.rectangle(banner_overlay, (0, 0), (w, banner_h), (18, 22, 28), -1)
        cv2.addWeighted(banner_overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.line(canvas, (0, banner_h), (w, banner_h), (50, 60, 75), 1)

        cv2.putText(canvas, "AI SMART CURRENCY AUTHENTICATOR & METAL DETECTOR", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2, cv2.LINE_AA)

        source_label = f"SOURCE: {self.config.source.upper()} | FPS: {self.fps:.1f}"
        cv2.putText(canvas, source_label, (w - 280, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)

        # 2. Draw Note Target Box / Contour
        if pred.verdict == "GENUINE":
            accent_color = (40, 220, 70)     # Emerald Green
        elif pred.verdict == "FAKE":
            accent_color = (40, 40, 235)     # Crimson Red
        else:
            accent_color = (0, 190, 245)     # Amber Yellow

        if det.contour_points is not None:
            pts = det.contour_points.reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=accent_color, thickness=2, lineType=cv2.LINE_AA)
            for pt in det.contour_points:
                cv2.circle(canvas, tuple(pt), 4, (255, 255, 255), -1)

        # 3. Floating Verdict Card (Top-Left under banner)
        card_w, card_h = 340, 120
        card_x, card_y = 16, banner_h + 16
        card_sub = canvas[card_y:card_y+card_h, card_x:card_x+card_w]
        if card_sub.shape[0] == card_h and card_sub.shape[1] == card_w:
            card_overlay = card_sub.copy()
            cv2.rectangle(card_overlay, (0, 0), (card_w, card_h), (14, 18, 24), -1)
            cv2.addWeighted(card_overlay, 0.88, card_sub, 0.12, 0, card_sub)
            cv2.rectangle(canvas, (card_x, card_y), (card_x + card_w, card_y + card_h), accent_color, 2)

            # Verdict text
            verdict_text = f"VERDICT: {pred.verdict}"
            cv2.putText(canvas, verdict_text, (card_x + 14, card_y + 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, accent_color, 2, cv2.LINE_AA)

            denom_text = f"Denomination: Rs. {pred.denomination}"
            cv2.putText(canvas, denom_text, (card_x + 14, card_y + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

            conf_text = f"Confidence: {pred.confidence * 100:.1f}%"
            cv2.putText(canvas, conf_text, (card_x + 14, card_y + 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 210, 230), 1, cv2.LINE_AA)

            # Confidence Mini Progress Bar
            bar_w = card_w - 28
            bar_fill = int(bar_w * float(pred.confidence))
            cv2.rectangle(canvas, (card_x + 14, card_y + 96), (card_x + 14 + bar_w, card_y + 104), (45, 50, 60), -1)
            cv2.rectangle(canvas, (card_x + 14, card_y + 96), (card_x + 14 + bar_fill, card_y + 104), accent_color, -1)

        # 4. Security Feature Checklist Panel (Bottom-Left)
        chk_w, chk_h = 350, 160
        chk_x, chk_y = 16, h - chk_h - 16
        chk_sub = canvas[chk_y:chk_y+chk_h, chk_x:chk_x+chk_w]
        if chk_sub.shape[0] == chk_h and chk_sub.shape[1] == chk_w:
            chk_overlay = chk_sub.copy()
            cv2.rectangle(chk_overlay, (0, 0), (chk_w, chk_h), (14, 18, 24), -1)
            cv2.addWeighted(chk_overlay, 0.88, chk_sub, 0.12, 0, chk_sub)
            cv2.rectangle(canvas, (chk_x, chk_y), (chk_x + chk_w, chk_y + chk_h), (50, 60, 75), 1)

            cv2.putText(canvas, "SECURITY FEATURE VERIFICATION", (chk_x + 12, chk_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 200), 1, cv2.LINE_AA)

            # Line items
            def draw_item(label: str, passed: bool, y_off: int):
                icon = "[PASS]" if passed else "[FAIL]"
                col = (0, 220, 80) if passed else (50, 50, 230)
                cv2.putText(canvas, label, (chk_x + 14, chk_y + y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)
                cv2.putText(canvas, icon, (chk_x + 265, chk_y + y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

            draw_item("Gandhi Portrait (Intaglio)", pred.gandhi_status, 42)
            num_label = f"Numeral ({pred.english_numeral or pred.denomination})"
            draw_item(num_label, pred.numeral_status or bool(pred.denomination), 66)
            draw_item("Security Thread (Hough)", pred.thread_status, 90)
            draw_item("Detail Sharpness (Intaglio)", pred.sharpness_status, 114)
            draw_item(f"Color ({pred.color_score*100:.0f}%)", pred.color_score >= 0.35, 138)

        # 5. Metal Detection Alert Badge (Top-Right under banner)
        badge_w, badge_h = 240, 55
        badge_x = w - badge_w - 16
        badge_y = banner_h + 16
        b_sub = canvas[badge_y:badge_y+badge_h, badge_x:badge_x+badge_w]
        if b_sub.shape[0] == badge_h and b_sub.shape[1] == badge_w:
            b_overlay = b_sub.copy()
            bg_color = (15, 15, 120) if metal_detected else (15, 45, 20)
            border_color = (0, 0, 255) if metal_detected else (0, 200, 100)
            cv2.rectangle(b_overlay, (0, 0), (badge_w, badge_h), bg_color, -1)
            cv2.addWeighted(b_overlay, 0.90, b_sub, 0.10, 0, b_sub)
            cv2.rectangle(canvas, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), border_color, 2)

            metal_title = "METAL DETECTED!" if metal_detected else "NO METAL DETECTED"
            metal_sub = "Coil / Proximity Alert" if metal_detected else "Inductive Sensor: Normal"
            cv2.putText(canvas, metal_title, (badge_x + 12, badge_y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, metal_sub, (badge_x + 12, badge_y + 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

        # 6. Canonical Warped View Thumbnail (Bottom-Right)
        th_w, th_h = 220, 100
        th_x = w - th_w - 16
        th_y = h - th_h - 40
        thumb = cv2.resize(det.warped_image, (th_w, th_h))
        canvas[th_y:th_y+th_h, th_x:th_x+th_w] = thumb
        cv2.rectangle(canvas, (th_x, th_y), (th_x + th_w, th_y + th_h), (200, 200, 200), 1)
        cv2.putText(canvas, "RECTIFIED WARP", (th_x + 8, th_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)

        # 7. Bottom Navigation Instructions Bar
        cv2.putText(canvas, "[Q]: Quit  |  [V]: Toggle Voice  |  [M]: Mock Metal  |  [D]: Debug  |  [S]: Snapshot",
                    (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 175, 185), 1, cv2.LINE_AA)

        return canvas

    def run(self):
        """Main real-time application processing loop."""
        logger.info("Starting real-time authentication pipeline. Press 'q' to exit.")
        window_name = "AI Smart Currency Authenticator"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                # 1. Grab frame from video source
                ret, frame = self.capture.read()
                if frame is None:
                    time.sleep(0.03)
                    continue

                # 2. Update FPS counter
                self._frame_count += 1
                if self._frame_count % 15 == 0:
                    now = time.time()
                    elapsed = now - self._fps_start_time
                    self.fps = 15.0 / (elapsed + 1e-5)
                    self._fps_start_time = now

                # 3. Preprocess frame (detect note & warp)
                det_result = self.preprocessor.detect_and_warp(frame)

                # 4. Run hybrid prediction
                pred_result = self.predictor.predict(det_result.warped_image)

                # 5. Read metal detector sensor state
                metal_detected = self.metal_client.is_detected()

                # 6. Trigger voice alert if necessary
                self.voice.announce_authentication(
                    pred_result.verdict, pred_result.denomination, metal_detected
                )

                # 7. Log to CSV
                self.log_result(pred_result, metal_detected)

                # 8. Render HUD
                hud_frame = self.draw_hud(frame, det_result, pred_result, metal_detected)

                # Display Debug Edge Mask window if toggled
                if self.debug_mode:
                    cv2.imshow("Debug Edge Mask", det_result.debug_mask)

                cv2.imshow(window_name, hud_frame)

                # 9. Handle Keypresses
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):  # q or ESC
                    logger.info("Exit key pressed. Terminating.")
                    break
                elif key in (ord('v'), ord('V')):
                    self.voice.set_enabled(not self.voice.enabled)
                    logger.info("Voice Assistant enabled: %s", self.voice.enabled)
                elif key in (ord('m'), ord('M')):
                    new_val = self.metal_client.toggle_mock_metal()
                    logger.info("Mock metal sensor toggled to: %s", new_val)
                elif key in (ord('d'), ord('D')):
                    self.debug_mode = not self.debug_mode
                    if not self.debug_mode:
                        try:
                            cv2.destroyWindow("Debug Edge Mask")
                        except Exception:
                            pass
                    logger.info("Debug mode toggled: %s", self.debug_mode)
                elif key in (ord('s'), ord('S')):
                    snap_name = f"snapshot_{int(time.time())}.jpg"
                    cv2.imwrite(snap_name, hud_frame)
                    logger.info("Saved snapshot: %s", snap_name)

        finally:
            self.capture.release()
            self.voice.stop()
            self.metal_client.stop()
            cv2.destroyAllWindows()
            logger.info("Application cleanly shut down.")


def main():
    parser = argparse.ArgumentParser(description="AI-Based Smart Currency Authentication & Metal Detection System")
    parser.add_argument("--source", default="laptop", choices=["laptop", "esp32"],
                        help="Video source: 'laptop' webcam or 'esp32' CAM stream")
    parser.add_argument("--url", default="http://192.168.1.100:81/stream",
                        help="ESP32-CAM MJPEG stream URL")
    parser.add_argument("--metal-url", default="http://192.168.1.100/metal",
                        help="ESP32 metal detector HTTP endpoint")
    parser.add_argument("--cam-index", type=int, default=0,
                        help="Webcam device index (default: 0)")
    parser.add_argument("--no-voice", action="store_true",
                        help="Disable voice speech feedback")
    args = parser.parse_args()

    config = AppConfig(
        source=args.source,
        camera_index=args.cam_index,
        esp32_stream_url=args.url,
        esp32_metal_url=args.metal_url,
        enable_voice=not args.no_voice,
    )

    app = CurrencyAuthenticatorApp(config)
    app.run()


if __name__ == "__main__":
    main()
