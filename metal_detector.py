"""
Metal Detector Sensor Integration Module.
Communicates with the ESP32-CAM (or Arduino) hardware over HTTP endpoint (/metal)
or USB Serial port, with interactive simulation mode for local hardware testing.
"""

import time
import logging
import threading
from typing import Optional, Dict
import requests

from config import AppConfig, DEFAULT_CONFIG

logger = logging.getLogger("MetalDetector")


class MetalDetectorClient:
    """
    Polls the ESP32-CAM metal sensor state asynchronously or reads USB serial data.
    Provides non-blocking queries and a software simulation override for testing.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.metal_url = self.config.esp32_metal_url
        self.serial_port = self.config.serial_port
        self.serial_baud = self.config.serial_baud

        self._metal_detected = False
        self._sensor_value = 0
        self._last_poll_time = 0.0
        self._mock_mode = False
        self._running = True
        self._lock = threading.Lock()

        # Serial connection handle
        self._serial_conn = None
        self._init_serial()

        # Start background polling worker
        self._thread = threading.Thread(target=self._poll_worker, daemon=True)
        self._thread.start()

    def _init_serial(self):
        """Attempts to open USB serial port if available."""
        try:
            import serial
            self._serial_conn = serial.Serial(self.serial_port, self.serial_baud, timeout=0.1)
            logger.info("Connected to hardware on serial port: %s", self.serial_port)
        except Exception:
            self._serial_conn = None

    def _poll_worker(self):
        """Background thread polling HTTP endpoint or reading Serial lines."""
        while self._running:
            if self._mock_mode:
                time.sleep(0.1)
                continue

            # 1. Try Serial first if connected
            if self._serial_conn and self._serial_conn.is_open:
                try:
                    line = self._serial_conn.readline().decode('utf-8', errors='ignore').strip()
                    if line:
                        if "METAL:1" in line or "DETECTED" in line.upper():
                            with self._lock:
                                self._metal_detected = True
                        elif "METAL:0" in line:
                            with self._lock:
                                self._metal_detected = False
                except Exception as e:
                    logger.debug("Serial read exception: %s", e)

            # 2. Try HTTP endpoint from ESP32-CAM if using esp32 source
            elif self.config.source == "esp32":
                try:
                    resp = requests.get(self.metal_url, timeout=0.8)
                    if resp.status_code == 200:
                        data = resp.json()
                        with self._lock:
                            self._metal_detected = bool(data.get("metal_detected", False))
                            self._sensor_value = int(data.get("analog_val", 0))
                except Exception:
                    # ESP32 offline or network timeout
                    pass

            time.sleep(0.15)

    def is_detected(self) -> bool:
        """Returns True if metal sensor is triggered."""
        with self._lock:
            return self._metal_detected

    def get_status(self) -> Dict[str, any]:
        """Returns dictionary of sensor telemetry."""
        with self._lock:
            return {
                "metal_detected": self._metal_detected,
                "sensor_value": self._sensor_value,
                "mock_active": self._mock_mode,
            }

    def toggle_mock_metal(self) -> bool:
        """Toggles simulated metal detection state for testing without physical sensors."""
        with self._lock:
            self._mock_mode = True
            self._metal_detected = not self._metal_detected
            logger.info("Mock Metal Detection toggled -> %s", self._metal_detected)
            return self._metal_detected

    def stop(self):
        """Stops background worker and closes serial connection."""
        self._running = False
        if self._serial_conn and self._serial_conn.is_open:
            try:
                self._serial_conn.close()
            except Exception:
                pass
