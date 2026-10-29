"""
Unified Video Capture module.
Supports:
  - Laptop / USB Webcam (DirectShow / default backend)
  - ESP32-CAM MJPEG Stream (e.g., http://<ip>:81/stream)
Features:
  - Threaded frame grabber to prevent buffer latency (zero-lag real-time)
  - Automatic reconnection handling with backoff on network dropouts
  - Graceful fallback and resolution configuration
"""

import time
import logging
import threading
from typing import Optional, Tuple
import cv2
import numpy as np
import requests

from config import AppConfig, DEFAULT_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Capture")


class UnifiedCapture:
    """
    Unified capture handler for both webcam and ESP32-CAM streams.
    Runs a background reading thread to keep only the latest frame available,
    eliminating video lag caused by OpenCV buffer queues.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.source = self.config.source.lower()
        self.stream_url = self.config.esp32_stream_url
        self.camera_index = self.config.camera_index
        self.target_width = self.config.capture_width
        self.target_height = self.config.capture_height

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_frame: Optional[np.ndarray] = None
        self._is_connected = False
        self._last_success_time = 0.0
        self._reconnect_interval = self.config.reconnect_interval_sec

        self._start_capture()

    def _start_capture(self):
        """Initializes and opens the capture backend."""
        self._running = True
        self._open_stream()
        self._thread = threading.Thread(target=self._capture_worker, daemon=True)
        self._thread.start()

    def _open_stream(self) -> bool:
        """Attempts to open either the webcam or ESP32-CAM stream."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            if self.source == "esp32":
                logger.info("Connecting to ESP32-CAM stream: %s", self.stream_url)
                # Try opening via OpenCV VideoCapture
                self._cap = cv2.VideoCapture(self.stream_url)
                # Configure buffer size to minimum to prevent lag
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                logger.info("Opening Laptop/USB Camera index: %d", self.camera_index)
                # On Windows, try cv2.CAP_DSHOW first for instant open, fallback if needed
                try:
                    self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                    if not self._cap.isOpened():
                        self._cap = cv2.VideoCapture(self.camera_index)
                except Exception:
                    self._cap = cv2.VideoCapture(self.camera_index)

                if self._cap.isOpened():
                    self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                    self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
                    self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            opened = self._cap.isOpened() if self._cap else False
            self._is_connected = opened
            if opened:
                logger.info("Successfully connected to capture source [%s].", self.source)
                self._last_success_time = time.time()
            else:
                logger.warning("Could not open source [%s]. Will retry in background.", self.source)
            return opened

    def _capture_worker(self):
        """Background thread constantly updating _latest_frame."""
        while self._running:
            if not self._is_connected or self._cap is None or not self._cap.isOpened():
                time.sleep(self._reconnect_interval)
                logger.info("Attempting reconnection to [%s]...", self.source)
                self._open_stream()
                continue

            try:
                ret, frame = self._cap.read()
                if ret and frame is not None and frame.size > 0:
                    with self._lock:
                        self._latest_frame = frame
                        self._is_connected = True
                        self._last_success_time = time.time()
                else:
                    # Frame read failed or stream closed
                    logger.warning("Frame read failed from [%s]. Checking connection...", self.source)
                    with self._lock:
                        self._is_connected = False
                    time.sleep(0.2)
            except Exception as e:
                logger.error("Exception in capture loop: %s", e)
                with self._lock:
                    self._is_connected = False
                time.sleep(0.5)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Retrieves the latest available frame.
        Returns:
            (ret, frame): ret is True if a fresh frame is ready, False otherwise.
        """
        with self._lock:
            if self._latest_frame is not None and self._is_connected:
                return True, self._latest_frame.copy()

        # If disconnected or initializing, generate a clean placeholder status frame
        placeholder = self._create_status_frame()
        return False, placeholder

    def _create_status_frame(self) -> np.ndarray:
        """Generates a placeholder frame when stream is reconnecting or unavailable."""
        frame = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
        # Gradient background
        for y in range(self.target_height):
            c = int(25 + 30 * (y / self.target_height))
            frame[y, :] = (c, c, int(c * 1.3))

        msg = f"Connecting to {self.source.upper()}..."
        sub = self.stream_url if self.source == "esp32" else f"Cam Index: {self.camera_index}"

        cv2.putText(
            frame, msg, (40, self.target_height // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, sub, (40, self.target_height // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, "Checking connection & retrying...", (40, self.target_height // 2 + 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA
        )
        return frame

    def is_connected(self) -> bool:
        """Returns True if stream is actively delivering frames."""
        with self._lock:
            return self._is_connected

    def release(self):
        """Stops the worker thread and releases video capture hardware."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
        logger.info("Video capture released.")

    def set_resolution(self, width: int, height: int):
        """Updates requested resolution for the camera source."""
        self.target_width = width
        self.target_height = height
        if self._cap and self.source != "esp32":
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)


def test_capture(source: str = "laptop", url: Optional[str] = None):
    """Simple test routine for video capture."""
    cfg = AppConfig(source=source)
    if url:
        cfg.esp32_stream_url = url
    cap = UnifiedCapture(cfg)

    print(f"Starting test for [{source}] source. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            status = "CONNECTED" if cap.is_connected() else "CONNECTING..."
            color = (0, 255, 0) if cap.is_connected() else (0, 0, 255)
            cv2.putText(frame, f"SOURCE: {source.upper()} | {status}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("Capture Test", frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="laptop", choices=["laptop", "esp32"])
    parser.add_argument("--url", default=None)
    args = parser.parse_args()
    test_capture(args.source, args.url)
