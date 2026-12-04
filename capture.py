"""
Unified Video Capture module.
Supports:
  - Laptop / USB Webcam (DirectShow / default backend)
  - ESP32-CAM MJPEG Stream (e.g., http://192.168.4.1:81/stream, http://192.168.4.1)
Features:
  - Automatic candidate URL discovery for ESP32-CAM AP mode (192.168.4.1)
  - Threaded frame grabber to prevent buffer latency (zero-lag real-time)
  - Dual backend: OpenCV VideoCapture + Direct HTTP MJPEG stream reader fallback
  - Automatic reconnection handling with backoff on network dropouts
"""

import time
import logging
import threading
from typing import Optional, Tuple, List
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
        self.stream_url = self._normalize_url(self.config.esp32_stream_url)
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
        self._active_url = self.stream_url

        self._start_capture()

    def _normalize_url(self, url: str) -> str:
        """Ensures URL has standard schema and standard stream endpoint if missing."""
        clean = url.strip()
        if not clean.startswith("http://") and not clean.startswith("https://"):
            clean = "http://" + clean
        return clean

    def _get_candidate_urls(self) -> List[str]:
        """Returns candidate streaming endpoints in order of priority."""
        url = self.stream_url.rstrip("/")
        candidates = [self.stream_url]

        # If base IP was provided without endpoint, add standard ESP32-CAM streaming endpoints
        if ":81/stream" not in url and "/stream" not in url:
            candidates.insert(0, f"{url}:81/stream")
            candidates.insert(1, f"{url}/stream")
            candidates.insert(2, f"{url}:81")
            candidates.insert(3, f"{url}/capture")

        # Deduplicate while preserving order
        seen = set()
        res = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                res.append(c)
        return res

    def _start_capture(self):
        """Initializes and opens the capture backend."""
        self._running = True
        self._thread = threading.Thread(target=self._capture_worker, daemon=True)
        self._thread.start()

    def _open_stream_cv(self, url: str) -> bool:
        """Attempts to open stream using OpenCV VideoCapture."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        try:
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    self._cap = cap
                    with self._lock:
                        self._latest_frame = frame
                        self._is_connected = True
                        self._active_url = url
                    logger.info("Connected to ESP32 stream via OpenCV: %s", url)
                    return True
            cap.release()
        except Exception as e:
            logger.debug("OpenCV stream attempt failed for %s: %s", url, e)
        return False

    def _http_stream_reader(self, url: str):
        """Reads MJPEG multipart stream directly over HTTP using requests."""
        logger.info("Starting direct HTTP stream consumer for: %s", url)
        try:
            resp = requests.get(url, stream=True, timeout=2.5)
            if resp.status_code != 200:
                return

            bytes_buf = bytes()
            for chunk in resp.iter_content(chunk_size=4096):
                if not self._running:
                    break
                bytes_buf += chunk
                a = bytes_buf.find(b'\xff\xd8')  # JPEG start
                b = bytes_buf.find(b'\xff\xd9')  # JPEG end
                if a != -1 and b != -1 and b > a:
                    jpg_data = bytes_buf[a:b+2]
                    bytes_buf = bytes_buf[b+2:]
                    frame = cv2.imdecode(np.frombuffer(jpg_data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None and frame.size > 0:
                        with self._lock:
                            self._latest_frame = frame
                            self._is_connected = True
                            self._last_success_time = time.time()
                            self._active_url = url
        except Exception as e:
            logger.debug("HTTP stream interrupted: %s", e)
            with self._lock:
                self._is_connected = False

    def _open_webcam(self) -> bool:
        """Opens laptop webcam."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            logger.info("Opening Laptop/USB Camera index: %d", self.camera_index)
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
            return opened

    def _capture_worker(self):
        """Worker thread coordinating frame grabbing and automatic reconnection."""
        while self._running:
            # 1. Laptop / Webcam Mode
            if self.source != "esp32":
                if not self._is_connected or self._cap is None or not self._cap.isOpened():
                    time.sleep(self._reconnect_interval)
                    self._open_webcam()
                    continue

                try:
                    ret, frame = self._cap.read()
                    if ret and frame is not None and frame.size > 0:
                        with self._lock:
                            self._latest_frame = frame
                            self._is_connected = True
                            self._last_success_time = time.time()
                    else:
                        with self._lock:
                            self._is_connected = False
                        time.sleep(0.1)
                except Exception:
                    with self._lock:
                        self._is_connected = False
                    time.sleep(0.5)

            # 2. ESP32-CAM Mode
            else:
                candidates = self._get_candidate_urls()
                connected = False

                for url in candidates:
                    if not self._running:
                        break

                    # Method A: Try OpenCV VideoCapture
                    if self._open_stream_cv(url):
                        connected = True
                        while self._running and self._is_connected:
                            try:
                                ret, frame = self._cap.read()
                                if ret and frame is not None and frame.size > 0:
                                    with self._lock:
                                        self._latest_frame = frame
                                        self._is_connected = True
                                        self._last_success_time = time.time()
                                else:
                                    with self._lock:
                                        self._is_connected = False
                                    break
                            except Exception:
                                with self._lock:
                                    self._is_connected = False
                                break
                            time.sleep(0.01)

                    # Method B: Fallback to Direct HTTP MJPEG Reader
                    if not connected and self._running:
                        try:
                            # Quick probe to see if host is responsive
                            r = requests.get(url, stream=True, timeout=1.2)
                            if r.status_code == 200:
                                self._http_stream_reader(url)
                                connected = True
                        except Exception:
                            pass

                if not connected:
                    with self._lock:
                        self._is_connected = False
                    time.sleep(self._reconnect_interval)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Retrieves the latest available frame.
        Returns:
            (ret, frame): ret is True if fresh frame is ready, False otherwise.
        """
        with self._lock:
            if self._latest_frame is not None and self._is_connected:
                return True, self._latest_frame.copy()

        # Generate status frame if disconnected
        placeholder = self._create_status_frame()
        return False, placeholder

    def _create_status_frame(self) -> np.ndarray:
        """Generates a placeholder frame when stream is reconnecting or unavailable."""
        frame = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
        for y in range(self.target_height):
            c = int(25 + 30 * (y / self.target_height))
            frame[y, :] = (c, c, int(c * 1.3))

        msg = f"Connecting to {self.source.upper()}..."
        sub = self._active_url if self.source == "esp32" else f"Cam Index: {self.camera_index}"

        cv2.putText(
            frame, msg, (40, self.target_height // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, sub, (40, self.target_height // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, "Checking candidate endpoints & retrying...", (40, self.target_height // 2 + 55),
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
