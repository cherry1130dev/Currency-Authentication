"""
Flask Web Dashboard for Smart Currency Authentication & Metal Detection System.
Provides a live video stream, real-time security feature telemetry,
metal detector alerts, and searchable CSV log history.
"""

import os
import csv
import time
import logging
import argparse
from typing import Dict, List
import cv2
from flask import Flask, render_template, Response, jsonify, send_file, request

from config import AppConfig, DEFAULT_CONFIG, BASE_DIR
from capture import UnifiedCapture
from preprocess import NotePreprocessor
from predict import HybridCurrencyPredictor
from metal_detector import MetalDetectorClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Dashboard")

app = Flask(__name__, template_folder="templates")

# Global pipeline instances
config: AppConfig = DEFAULT_CONFIG
capture: UnifiedCapture = None
preprocessor: NotePreprocessor = None
predictor: HybridCurrencyPredictor = None
metal_client: MetalDetectorClient = None

# Real-time state cache
latest_telemetry: Dict[str, any] = {
    "verdict": "UNCERTAIN",
    "denomination": "--",
    "confidence": 0.0,
    "thread_status": False,
    "sharpness_status": False,
    "watermark_status": False,
    "color_score": 0.0,
    "metal_detected": False,
    "fps": 0.0,
}


def generate_frames():
    """Generates MJPEG multipart video frames with HUD annotations."""
    global latest_telemetry
    fps_counter = 0
    fps_start = time.time()
    current_fps = 0.0

    while True:
        ret, frame = capture.read()
        if not ret or frame is None:
            time.sleep(0.04)
            continue

        fps_counter += 1
        if fps_counter % 12 == 0:
            elapsed = time.time() - fps_start
            current_fps = 12.0 / (elapsed + 1e-5)
            fps_start = time.time()

        det_result = preprocessor.detect_and_warp(frame)
        pred_result = predictor.predict(det_result.warped_image)
        metal_detected = metal_client.is_detected()

        # Update global telemetry
        latest_telemetry = {
            "verdict": pred_result.verdict,
            "denomination": pred_result.denomination,
            "confidence": float(pred_result.confidence),
            "thread_status": bool(pred_result.thread_status),
            "sharpness_status": bool(pred_result.sharpness_status),
            "watermark_status": bool(pred_result.watermark_status),
            "color_score": float(pred_result.color_score),
            "gandhi_status": bool(pred_result.gandhi_status),
            "english_numeral": pred_result.english_numeral,
            "hindi_numeral": pred_result.hindi_numeral,
            "numeral_status": bool(pred_result.numeral_status),
            "metal_detected": bool(metal_detected),
            "fps": float(current_fps),
        }

        # Draw HUD overlay for web stream
        annotated = frame.copy()
        if pred_result.verdict == "GENUINE":
            color = (0, 230, 118)
        elif pred_result.verdict == "FAKE":
            color = (0, 23, 255)
        else:
            color = (0, 214, 255)

        if det_result.contour_points is not None:
            pts = det_result.contour_points.reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

        # Header overlay
        cv2.putText(annotated, f"{pred_result.display_label} | FPS: {current_fps:.1f}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2)

        if metal_detected:
            cv2.putText(annotated, "[ALERT: METAL DETECTED]", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 255), 2)

        # Encode frame to JPEG
        ret_enc, buffer = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret_enc:
            continue

        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route("/")
def index():
    """Serves the main dashboard user interface."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Streams MJPEG video from the camera pipeline."""
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    """Returns current real-time telemetry as JSON."""
    return jsonify(latest_telemetry)


@app.route("/api/logs")
def api_logs():
    """Returns recent log rows from CSV."""
    log_file = config.log_file
    if not os.path.exists(log_file):
        return jsonify([])

    rows = []
    try:
        with open(log_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append({
                    "timestamp": r.get("Timestamp", ""),
                    "source": r.get("Source", ""),
                    "denomination": r.get("Denomination", ""),
                    "verdict": r.get("Verdict", ""),
                    "confidence": r.get("Confidence", ""),
                    "thread_status": r.get("Thread_Status", ""),
                    "sharpness_status": r.get("Sharpness_Status", ""),
                    "watermark_status": r.get("Watermark_Status", ""),
                    "metal_detected": r.get("Metal_Detected", ""),
                })
        return jsonify(rows[-25:][::-1])  # return last 25 entries, newest first
    except Exception as e:
        logger.error("Error reading CSV log: %s", e)
        return jsonify([])


@app.route("/api/toggle_metal", methods=["POST"])
def api_toggle_metal():
    """Toggles simulated metal detector sensor."""
    new_state = metal_client.toggle_mock_metal()
    return jsonify({"success": True, "metal_detected": new_state})


@app.route("/api/export_logs")
def api_export_logs():
    """Downloads the CSV authentication log."""
    log_file = config.log_file
    if os.path.exists(log_file):
        return send_file(log_file, as_attachment=True, download_name="currency_authentication_log.csv")
    return ("Log file does not exist yet.", 404)


def start_dashboard(host: str = "0.0.0.0", port: int = 5000):
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Currency Authenticator Web Dashboard")
    parser.add_argument("--source", default="laptop", choices=["laptop", "esp32"])
    parser.add_argument("--url", default="http://192.168.1.100:81/stream")
    parser.add_argument("--metal-url", default="http://192.168.1.100/metal")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    config = AppConfig(
        source=args.source,
        esp32_stream_url=args.url,
        esp32_metal_url=args.metal_url,
    )

    capture = UnifiedCapture(config)
    preprocessor = NotePreprocessor(config)
    predictor = HybridCurrencyPredictor(config)
    metal_client = MetalDetectorClient(config)

    print(f"\n=======================================================")
    print(f" Web Dashboard launched at: http://localhost:{args.port}")
    print(f" Source: {args.source.upper()}")
    print(f"=======================================================\n")

    start_dashboard(port=args.port)
