"""
Flask Web Dashboard for Smart Currency Authentication System.
Provides a live MJPEG video stream, real-time security feature telemetry,
AI authentication verdicts, and searchable CSV log history.
"""

import os
import csv
import json
import time
import logging
import argparse
import threading
from urllib.parse import urlparse
from typing import Dict, Tuple
import cv2
import requests
from flask import Flask, render_template, Response, jsonify, send_file, request

from config import AppConfig, DEFAULT_CONFIG, BASE_DIR
from capture import UnifiedCapture
from preprocess import NotePreprocessor
from predict import HybridCurrencyPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Dashboard")

app = Flask(__name__, template_folder="templates")

CAMERA_CONFIG_FILE = os.path.join(BASE_DIR, "esp32_config.json")

# Global pipeline instances
config: AppConfig = DEFAULT_CONFIG
capture: UnifiedCapture = None
capture_lock = threading.Lock()
preprocessor: NotePreprocessor = None
predictor: HybridCurrencyPredictor = None
flash_state: bool = False

# Real-time state cache
latest_telemetry: Dict[str, any] = {
    "verdict": "UNCERTAIN",
    "denomination": "--",
    "confidence": 0.0,
    "thread_status": False,
    "sharpness_status": False,
    "watermark_status": False,
    "color_score": 0.0,
    "gandhi_status": False,
    "english_numeral": "",
    "hindi_numeral": "",
    "numeral_status": False,
    "source": "ESP32",
    "fps": 0.0,
    "connected": False,
    "flash_on": False,
    "esp32_stream_url": DEFAULT_CONFIG.esp32_stream_url,
    "active_url": DEFAULT_CONFIG.esp32_stream_url,
}


def normalize_esp32_url(raw_value: str) -> Tuple[str, str]:
    """
    Normalizes user-entered ESP32 IP or stream URL.
    Examples:
      '172.29.97.205'            -> ('http://172.29.97.205:81/stream', '172.29.97.205')
      'http://172.29.97.205'     -> ('http://172.29.97.205:81/stream', '172.29.97.205')
      '172.29.97.205/capture'    -> ('http://172.29.97.205/capture', '172.29.97.205')
    """
    clean = (raw_value or "").strip()
    if not clean:
        raise ValueError("ESP32 IP or stream URL cannot be empty.")

    if not clean.startswith(("http://", "https://")):
        clean = "http://" + clean

    parsed = urlparse(clean)
    if not parsed.hostname or any(ch.isspace() for ch in parsed.hostname):
        raise ValueError("Invalid ESP32 IP address or URL.")

    if parsed.path in ("", "/"):
        port = parsed.port or 81
        normalized = f"{parsed.scheme}://{parsed.hostname}:{port}/stream"
    else:
        netloc = f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
        normalized = f"{parsed.scheme}://{netloc}{parsed.path}"
        if parsed.query:
            normalized += f"?{parsed.query}"

    return normalized, parsed.hostname


def load_saved_camera_settings() -> Dict[str, str]:
    """Loads manually saved ESP32 IP/source settings from disk if available."""
    settings = {
        "source": DEFAULT_CONFIG.source,
        "esp32_stream_url": DEFAULT_CONFIG.esp32_stream_url,
        "esp32_ip": urlparse(DEFAULT_CONFIG.esp32_stream_url).hostname or "",
    }
    if not os.path.exists(CAMERA_CONFIG_FILE):
        return settings

    try:
        with open(CAMERA_CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        saved_url = data.get("esp32_stream_url") or data.get("esp32_ip", "")
        if saved_url:
            norm_url, host = normalize_esp32_url(saved_url)
            settings["esp32_stream_url"] = norm_url
            settings["esp32_ip"] = host
        saved_source = str(data.get("source", "")).lower()
        if saved_source in ("esp32", "laptop"):
            settings["source"] = saved_source
        logger.info("Loaded saved camera settings from %s: %s (%s)",
                    CAMERA_CONFIG_FILE, settings["esp32_stream_url"], settings["source"])
    except Exception as e:
        logger.warning("Could not read saved camera config (%s): %s", CAMERA_CONFIG_FILE, e)

    return settings


def save_camera_settings(source: str, stream_url: str) -> Dict[str, str]:
    """Persists ESP32 IP/URL and source selection to disk for future runs."""
    norm_url, host = normalize_esp32_url(stream_url)
    payload = {
        "source": source if source in ("esp32", "laptop") else "esp32",
        "esp32_ip": host,
        "esp32_stream_url": norm_url,
    }
    with open(CAMERA_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved camera settings to %s: %s", CAMERA_CONFIG_FILE, payload)
    return payload


def generate_frames():
    """Generates MJPEG multipart video frames with HUD annotations."""
    global latest_telemetry
    fps_counter = 0
    fps_start = time.time()
    current_fps = 0.0

    while True:
        with capture_lock:
            active_cap = capture
            active_cfg = config

        if active_cap is None:
            time.sleep(0.05)
            continue

        ret, frame = active_cap.read()
        if frame is None:
            time.sleep(0.04)
            continue

        cap_info = active_cap.get_status_info()

        if not ret:
            latest_telemetry["fps"] = 0.0
            latest_telemetry["connected"] = False
            latest_telemetry["flash_on"] = flash_state
            latest_telemetry["source"] = active_cfg.source.upper()
            latest_telemetry["esp32_stream_url"] = active_cfg.esp32_stream_url
            latest_telemetry["active_url"] = cap_info["active_url"]
            ret_enc, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret_enc:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.25)
            continue

        fps_counter += 1
        if fps_counter % 12 == 0:
            elapsed = time.time() - fps_start
            current_fps = 12.0 / (elapsed + 1e-5)
            fps_start = time.time()

        det_result = preprocessor.detect_and_warp(frame)
        pred_result = predictor.predict(det_result.warped_image)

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
            "source": active_cfg.source.upper(),
            "fps": float(current_fps),
            "connected": True,
            "flash_on": flash_state,
            "esp32_stream_url": active_cfg.esp32_stream_url,
            "active_url": cap_info["active_url"],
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
        header_text = f"{pred_result.display_label} | FPS: {current_fps:.1f} ({active_cfg.source.upper()})"
        cv2.putText(annotated, header_text, (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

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
    return render_template(
        "index.html",
        saved_source=config.source,
        saved_esp32_url=config.esp32_stream_url,
        saved_esp32_ip=urlparse(config.esp32_stream_url).hostname or "",
    )


@app.route("/video_feed")
def video_feed():
    """Streams MJPEG video from the camera pipeline."""
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    """Returns current real-time telemetry as JSON."""
    with capture_lock:
        active_cap = capture
        active_cfg = config
    snapshot = dict(latest_telemetry)
    snapshot["source"] = active_cfg.source.upper()
    snapshot["esp32_stream_url"] = active_cfg.esp32_stream_url
    snapshot["flash_on"] = flash_state
    if active_cap is not None:
        info = active_cap.get_status_info()
        snapshot["connected"] = info["connected"]
        snapshot["active_url"] = info["active_url"]
        snapshot["last_error"] = info["last_error"]
    return jsonify(snapshot)


@app.route("/api/flash", methods=["POST"])
def api_flash():
    """Toggles or sets the ESP32-CAM Flash LED (GPIO 4) over HTTP port 80."""
    global flash_state
    with capture_lock:
        active_cfg = config

    if active_cfg.source != "esp32":
        return jsonify({"error": "Flash LED is only available when ESP32-CAM source is active."}), 400

    parsed = urlparse(active_cfg.esp32_stream_url)
    if not parsed.hostname:
        return jsonify({"error": "No valid ESP32-CAM IP address configured."}), 400

    data = request.get_json(silent=True) or {}
    if "state" in data:
        raw_state = data["state"]
        if isinstance(raw_state, str):
            target_on = raw_state.strip().lower() in ("1", "true", "on")
        else:
            target_on = bool(raw_state)
    else:
        target_on = not flash_state

    scheme = parsed.scheme or "http"
    # Port 81 serves MJPEG stream; control endpoints (/flash, /capture) run on port 80
    if parsed.port and parsed.port != 81:
        flash_url = f"{scheme}://{parsed.hostname}:{parsed.port}/flash"
    else:
        flash_url = f"{scheme}://{parsed.hostname}/flash"

    try:
        resp = requests.get(flash_url, params={"state": "1" if target_on else "0"}, timeout=2.5)
        if resp.status_code != 200:
            return jsonify({"error": f"ESP32-CAM returned HTTP {resp.status_code} for Flash LED."}), 502

        confirmed_on = target_on
        try:
            esp_json = resp.json()
            if "flash" in esp_json:
                confirmed_on = str(esp_json["flash"]).upper() == "ON"
        except Exception:
            pass

        flash_state = confirmed_on
        latest_telemetry["flash_on"] = flash_state
        return jsonify({
            "status": "ok",
            "flash_on": flash_state,
            "flash": "ON" if flash_state else "OFF",
            "url": flash_url,
        })
    except Exception as e:
        logger.warning("Failed to control ESP32 Flash LED at %s: %s", flash_url, e)
        return jsonify({"error": f"Could not reach ESP32-CAM Flash LED at {flash_url}"}), 502


@app.route("/api/camera_config", methods=["GET", "POST"])
def api_camera_config():
    """Gets or updates the saved ESP32-CAM IP/URL and switches the live stream."""
    global config, capture, flash_state

    if request.method == "GET":
        with capture_lock:
            active_cap = capture
            active_cfg = config
        info = active_cap.get_status_info() if active_cap is not None else {
            "connected": False, "active_url": active_cfg.esp32_stream_url, "last_error": ""
        }
        return jsonify({
            "source": active_cfg.source,
            "esp32_stream_url": active_cfg.esp32_stream_url,
            "esp32_ip": urlparse(active_cfg.esp32_stream_url).hostname or "",
            "connected": info["connected"],
            "active_url": info["active_url"],
            "last_error": info["last_error"],
        })

    data = request.get_json(silent=True) or {}
    new_source = str(data.get("source") or config.source).lower().strip()
    if new_source not in ("esp32", "laptop"):
        return jsonify({"error": "Invalid source. Expected 'esp32' or 'laptop'."}), 400

    raw_ip_or_url = (data.get("esp32_url") or data.get("esp32_ip") or data.get("url") or "").strip()
    target_url = config.esp32_stream_url
    if raw_ip_or_url:
        try:
            target_url, _ = normalize_esp32_url(raw_ip_or_url)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
    elif new_source == "esp32":
        return jsonify({"error": "Please enter an ESP32-CAM IP address or stream URL."}), 400

    saved = save_camera_settings(new_source, target_url)

    new_config = AppConfig(
        source=saved["source"],
        camera_index=config.camera_index,
        esp32_stream_url=saved["esp32_stream_url"],
    )

    with capture_lock:
        old_cap = capture
        capture = None
        config = new_config

    if old_cap is not None:
        old_cap.release()

    new_cap = UnifiedCapture(new_config)
    with capture_lock:
        capture = new_cap

    flash_state = False
    latest_telemetry["fps"] = 0.0
    latest_telemetry["connected"] = False
    latest_telemetry["flash_on"] = False
    latest_telemetry["source"] = new_config.source.upper()
    latest_telemetry["esp32_stream_url"] = new_config.esp32_stream_url
    latest_telemetry["active_url"] = new_config.esp32_stream_url

    return jsonify({
        "status": "saved",
        "source": saved["source"],
        "esp32_ip": saved["esp32_ip"],
        "esp32_stream_url": saved["esp32_stream_url"],
    })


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
                })
        return jsonify(rows[-25:][::-1])  # return last 25 entries, newest first
    except Exception as e:
        logger.error("Error reading CSV log: %s", e)
        return jsonify([])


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
    parser.add_argument("--source", default=None, choices=["esp32", "laptop"],
                        help="Video source: 'esp32' (ESP32-CAM stream) or 'laptop' webcam (defaults to saved dashboard config)")
    parser.add_argument("--url", default=None,
                        help="ESP32-CAM IP or MJPEG stream URL (defaults to saved IP from web dashboard)")
    parser.add_argument("--cam-index", type=int, default=0,
                        help="Webcam device index if source is laptop (default: 0)")
    parser.add_argument("--port", type=int, default=5000,
                        help="Web dashboard HTTP port (default: 5000)")
    args = parser.parse_args()

    saved_settings = load_saved_camera_settings()
    active_source = args.source or saved_settings["source"]
    if args.url:
        try:
            active_url, _ = normalize_esp32_url(args.url)
        except ValueError:
            active_url = args.url
    else:
        active_url = saved_settings["esp32_stream_url"]

    config = AppConfig(
        source=active_source,
        camera_index=args.cam_index,
        esp32_stream_url=active_url,
    )

    capture = UnifiedCapture(config)
    preprocessor = NotePreprocessor(config)
    predictor = HybridCurrencyPredictor(config)

    print(f"\n=======================================================")
    print(f" Web Dashboard launched at: http://localhost:{args.port}")
    print(f" Camera Stream Source: {config.source.upper()}")
    if config.source == "esp32":
        print(f" ESP32-CAM URL: {config.esp32_stream_url}")
    print(f"=======================================================\n")

    start_dashboard(port=args.port)
