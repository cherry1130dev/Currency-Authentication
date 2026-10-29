"""
Configuration module for AI-Based Smart Currency Authentication and Metal Detection System.
Centralizes video source parameters, feature thresholds, denomination specifications,
model paths, and audio/logging options.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Base Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
GENUINE_DIR = os.path.join(DATASET_DIR, "genuine")
FAKE_DIR = os.path.join(DATASET_DIR, "fake")
REFERENCES_DIR = os.path.join(DATASET_DIR, "references")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Supported Indian Rupee denominations
DENOMINATIONS: List[str] = ["10", "20", "50", "100", "200", "500"]

# Hindi (Devanagari) Numeral mapping
HINDI_NUMERAL_MAP: Dict[str, str] = {
    "10": "१०",
    "20": "२०",
    "50": "५०",
    "100": "१००",
    "200": "२००",
    "500": "५००",
}

# Ensure directories exist
for directory in [
    DATASET_DIR,
    GENUINE_DIR,
    FAKE_DIR,
    REFERENCES_DIR,
    MODELS_DIR,
    LOGS_DIR,
    *[os.path.join(GENUINE_DIR, d) for d in DENOMINATIONS],
]:
    os.makedirs(directory, exist_ok=True)


# Denomination Color & Dimension Signatures (HSV ranges for Indian Notes)
# Hue: 0-179, Saturation: 0-255, Value: 0-255
DENOMINATION_SPECS: Dict[str, dict] = {
    "10": {
        "name": "Ten Rupees",
        "theme_color": "Chocolate Brown",
        "color_bgr": (30, 60, 120),  # display color
        "hsv_ranges": [
            ((6, 35, 35), (22, 160, 160)),   # Earthy brown
        ],
        "aspect_ratio": 1.95,  # 123 mm x 63 mm
        "has_windowed_thread": False,
        "has_solid_thread": True,
    },
    "20": {
        "name": "Twenty Rupees",
        "theme_color": "Greenish Yellow",
        "color_bgr": (40, 180, 180),
        "hsv_ranges": [
            ((28, 50, 60), (50, 220, 230)),  # Greenish yellow
        ],
        "aspect_ratio": 2.05,  # 129 mm x 63 mm
        "has_windowed_thread": True,
    },
    "50": {
        "name": "Fifty Rupees",
        "theme_color": "Fluorescent Blue",
        "color_bgr": (220, 160, 40),
        "hsv_ranges": [
            ((80, 50, 70), (108, 255, 255)), # Cyan / Fluorescent blue
        ],
        "aspect_ratio": 2.05,  # 135 mm x 66 mm
        "has_windowed_thread": True,
    },
    "100": {
        "name": "One Hundred Rupees",
        "theme_color": "Lavender",
        "color_bgr": (180, 100, 150),
        "hsv_ranges": [
            ((105, 18, 55), (158, 200, 245)), # Lavender / Violet / Slate purple
            ((92, 22, 60), (115, 170, 230)),  # Indigo / Blue-violet transition
        ],
        "aspect_ratio": 2.15,  # 142 mm x 66 mm
        "has_windowed_thread": True,
    },
    "200": {
        "name": "Two Hundred Rupees",
        "theme_color": "Bright Orange-Yellow",
        "color_bgr": (30, 140, 240),
        "hsv_ranges": [
            ((12, 90, 100), (28, 255, 255)),  # Vibrant orange/yellow
        ],
        "aspect_ratio": 2.21,  # 146 mm x 66 mm
        "has_windowed_thread": True,
    },
    "500": {
        "name": "Five Hundred Rupees",
        "theme_color": "Stone Grey",
        "color_bgr": (130, 140, 140),
        "hsv_ranges": [
            ((18, 6, 50), (60, 48, 180)),     # Stone grey with olive undertone
            ((0, 0, 50), (179, 20, 175)),     # Neutral desaturated paper only
        ],
        "aspect_ratio": 2.27,  # 150 mm x 66 mm
        "has_windowed_thread": True,
    },
    "2000": {
        "name": "Two Thousand Rupees",
        "theme_color": "Magenta",
        "color_bgr": (160, 40, 180),
        "hsv_ranges": [
            ((148, 50, 80), (175, 245, 245)), # Magenta / Deep Pink
        ],
        "aspect_ratio": 2.50,  # 166 mm x 66 mm
        "has_windowed_thread": True,
    },
}


@dataclass
class AppConfig:
    # Video Source
    source: str = "laptop"  # 'laptop' or 'esp32'
    camera_index: int = 0
    esp32_stream_url: str = "http://192.168.1.100:81/stream"
    esp32_metal_url: str = "http://192.168.1.100/metal"
    serial_port: str = "COM3"
    serial_baud: int = 115200

    # Stream Frame Settings
    capture_width: int = 640
    capture_height: int = 480
    fps_limit: int = 30
    reconnect_interval_sec: float = 2.0

    # Note Canonical Warp Size (Width x Height) - Standard ratio ~ 2.14
    canonical_width: int = 600
    canonical_height: int = 280

    # Note Detection Preprocessing Thresholds
    min_contour_area: int = 22000
    canny_thresh1: int = 50
    canny_thresh2: int = 150
    aspect_ratio_min: float = 1.40
    aspect_ratio_max: float = 2.95

    # Classical Feature Verification Thresholds
    laplacian_sharpness_threshold: float = 65.0   # Genuine notes have sharp intaglio print
    security_thread_min_ratio: float = 0.55       # Continuous/segmented vertical thread detected
    watermark_contrast_min: float = 12.0          # Transmitted/reflected watermark contrast
    orb_min_good_matches: int = 12                # Keypoints matched against genuine templates
    orb_ransac_reproj_thresh: float = 3.0

    # Security Feature Region Offsets (Normalized [ymin, ymax, xmin, xmax])
    # Relative to warped canonical currency note
    roi_watermark: Tuple[float, float, float, float] = (0.15, 0.85, 0.04, 0.28)
    roi_security_thread: Tuple[float, float, float, float] = (0.05, 0.95, 0.38, 0.49)
    roi_portrait: Tuple[float, float, float, float] = (0.15, 0.85, 0.52, 0.82)
    roi_serial_bottom_right: Tuple[float, float, float, float] = (0.75, 0.95, 0.65, 0.97)

    # Hybrid Decision Weights & Thresholds
    cnn_weight: float = 0.60
    feature_weight: float = 0.40
    genuine_threshold: float = 0.68
    fake_threshold: float = 0.40

    # Voice / Audio Feedback
    enable_voice: bool = True
    voice_cooldown_sec: float = 3.2
    voice_rate: int = 165
    voice_volume: float = 1.0

    # Model Files
    model_path: str = os.path.join(MODELS_DIR, "currency_mobilenetv2.h5")
    keras_model_path: str = os.path.join(MODELS_DIR, "currency_mobilenetv2.keras")
    tflite_path: str = os.path.join(MODELS_DIR, "currency_mobilenetv2.tflite")
    labels_path: str = os.path.join(MODELS_DIR, "labels.json")

    # Logging
    log_file: str = os.path.join(LOGS_DIR, "authentication_log.csv")


# Global default configuration instance
DEFAULT_CONFIG = AppConfig()
