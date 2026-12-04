# AI-Based Smart Currency Authentication & Camera Stream System

An edge computer vision and IoT system designed to verify the authenticity of Indian Currency Notes (₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000), detect counterfeit signatures in real time, stream live video from an AI-Thinker ESP32-CAM (or laptop webcam), provide voice accessibility for visually impaired users, and display live telemetry on a modern web dashboard.

---

## Key Highlights

- **Live Camera Streaming**: Stream high-frame-rate MJPEG video directly from an AI-Thinker ESP32-CAM (`http://<ESP32_IP>:81/stream`) or local USB/laptop webcam with zero-lag background buffering and automatic reconnect.
- **Hybrid AI Decision Engine**: Blends deep learning (**MobileNetV2** transfer learning) with classical computer vision security checks (Security Thread Hough detection, Intaglio microprinting sharpness, Watermark gradient variance, and HSV denomination color matching).
- **Modern Web Dashboard**: Flask web interface with live MJPEG camera feed, real-time security feature checklist gauges, and historical CSV scan export.
- **Audio Feedback for Visually Impaired Users**: Low-latency, non-blocking voice synthesizer announces denomination and counterfeit status with intelligent debouncing.
- **Edge Deployment Ready**: Saves and converts trained models to both native Keras (`.keras`/`.h5`) and quantized **TensorFlow Lite (`.tflite`)** for microcontrollers, Raspberry Pi, or edge gateways.

---

## Project Structure

```
currency_authenticator/
├── setup_env.bat              # One-click environment installer for any new Windows laptop
├── test_images.bat            # One-click batch tester for sample currency images
├── run_dashboard.bat          # One-click launcher for Web Dashboard (http://localhost:5000)
├── run_app.bat                # One-click launcher for Desktop HUD viewer
├── test_image.py              # CLI & batch image evaluation tool with HUD annotations
├── test_images/               # Sample banknote images (₹10 to ₹2000 & fake notes) for testing
│   └── output/                # Auto-generated annotated verdict images
├── config.py                  # Source selection, URLs, thresholds, and color specs
├── capture.py                 # Unified capture (ESP32 stream + webcam, auto-reconnect, zero-lag grabber)
├── preprocess.py              # Contour detection, specular glare reduction, and 4-point perspective warp
├── features.py                # Classical CV: HSV histogram, vertical Hough thread, watermark, Laplacian/FFT sharpness, LBP texture, ORB
├── train_model.py             # MobileNetV2 transfer learning, data augmentation, confusion matrix, .h5 and .tflite export
├── predict.py                 # Hybrid inference engine: weighted CNN confidence + classical feature scores
├── app.py                     # Main real-time HUD loop with bounding box, security checklist, and camera telemetry
├── voice.py                   # Asynchronous text-to-speech assistant for visually impaired users
├── collect_data.py            # Interactive keypress dataset collection and burst capture tool
├── dashboard.py               # Flask web dashboard with live video stream and REST telemetry API
├── templates/
│   └── index.html             # Glassmorphism dark-mode web dashboard UI
├── firmware/
│   └── esp32_cam/
│       ├── esp32_cam.ino      # High-performance ESP32-CAM video streamer sketch (:81/stream)
│       └── camera_pins.h      # AI-Thinker pin definitions
├── HARDWARE_GUIDE.md          # Comprehensive ESP32-CAM FTDI wiring and flashing guide
├── dataset/
│   ├── genuine/{10,20,50,100,200,500,2000}/
│   ├── fake/
│   └── references/
├── models/
│   ├── currency_mobilenetv2.keras
│   ├── currency_mobilenetv2.tflite
│   ├── labels.json
│   └── confusion_matrix.png
├── logs/
│   └── authentication_log.csv
├── requirements.txt           # Unified Python dependency list
└── README.md
```

---

## Hardware Setup: AI-Thinker ESP32-CAM

Flashed using Arduino IDE with `firmware/esp32_cam/esp32_cam.ino`.

### Pinout & FTDI Programming Map:
| FTDI Programmer Pin | ESP32-CAM Pin | Purpose |
|---|---|---|
| **5V / VCC** | **5V Pin** | Power supply (Use 5V >= 1.5A to prevent brownouts) |
| **GND** | **GND Pin** | Common ground |
| **TXD** | **U0R (GPIO 3)** | UART RX |
| **RXD** | **U0T (GPIO 1)** | UART TX |
| **GND** | **GPIO 0** | Connect to GND while flashing; disconnect to run |

> [!TIP]
> See [HARDWARE_GUIDE.md](file:///c:/Users/chara/Desktop/Currency%20Authentication/HARDWARE_GUIDE.md) for full circuit schematics, FTDI wiring diagrams, and troubleshooting tips.

---

### Flashing Firmware in Arduino IDE

1. Install ESP32 board package in Arduino IDE: `https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`
2. Select Board: `AI Thinker ESP32-CAM`, CPU: `240MHz`, Partition: `Huge APP (3MB No OTA)`, PSRAM: `Enabled`
3. Update Wi-Fi SSID and password in `firmware/esp32_cam/esp32_cam.ino`.
4. Connect **GPIO 0 to GND**, press **RST**, and click **Upload**.
5. Once uploaded, disconnect GPIO 0 from GND and press **RST**. Open Serial Monitor at `115200` baud to view your stream URL (`http://<ESP32_IP>:81/stream`).

---

---

## Quick Setup for a New Laptop (Transfer Guide)

When moving or copying this project to another laptop, follow these simple steps:

### 1. Prerequisites on the New Laptop
- Install **Python 3.10** or **Python 3.11** (64-bit) from [python.org](https://www.python.org/downloads/).
- **CRITICAL**: During Python installation, check the box: **`Add python.exe to PATH`**.

### 2. Automatic One-Click Setup
1. Copy or transfer the `Currency Authentication` folder to the new laptop.
2. Open the folder and double-click:
   ```cmd
   setup_env.bat
   ```
   *This script automatically:*
   - Checks that Python is in your PATH.
   - Creates a dedicated, isolated virtual environment (`venv`).
   - Upgrades `pip` and installs all dependencies from `requirements.txt`.
   - Runs an automatic verification test to confirm all libraries (`OpenCV`, `TensorFlow`, `Flask`, `PIL`, `pyttsx3`, `pywin32`) load properly.

---

## Running the Applications

### 1. One-Click Launchers (Recommended)
- **Live Camera - ESP32-CAM**: Double-click `run_cam_esp32.bat` (or `run_app.bat`) to stream from `http://192.168.4.1:81/stream`.
- **Live Camera - Laptop Webcam**: Double-click `run_cam_laptop.bat` to test with your built-in laptop / USB webcam.
- **Web Dashboard**: Double-click `run_dashboard.bat` (opens `http://localhost:5000` with live gauges and video feed).
- **Offline Image Test Suite**: Double-click `test_images.bat` (evaluates all notes in `test_images/` without needing a camera).
- **Process New Downloaded Notes**: Double-click `process_downloaded.bat` (splits new dual-sided images into front & back).

---

### 2. Testing Images Offline (No Camera Required)
```bash
# Test all images in test_images/ and save annotated overlays:
python test_image.py

# Test a specific image:
python test_image.py --image test_images/sample_500_rupees.jpg

# Show interactive OpenCV window for each test image:
python test_image.py --show
```
*Results with security checklists and banners are automatically saved to `test_images/output/`.*

---

### 3. Manual Command-Line Usage

#### A. Web Dashboard (Flask)
```bash
# Activate virtual environment
.\venv\Scripts\activate

# Run with ESP32-CAM stream (Default)
python dashboard.py --source esp32 --url http://192.168.4.1:81/stream --port 5000

# Run with Laptop / USB Webcam
python dashboard.py --source laptop --port 5000
```
Open your browser and navigate to: **`http://localhost:5000`**

#### B. Main Real-Time Desktop Application (OpenCV HUD)
```bash
# Run with ESP32-CAM stream (Default)
python app.py --source esp32 --url http://192.168.4.1:81/stream

# Run with Laptop / USB Webcam
python app.py --source laptop
```

**Key Controls inside HUD Window:**
- `Q` or `ESC`: Quit application
- `V`: Toggle voice audio synthesizer on / off
- `D`: Toggle debug edge mask & contour analysis window
- `S`: Save instantaneous snapshot with HUD annotations

---

### C. Dataset Collection Helper

To collect training samples using the camera:
```bash
python collect_data.py --source laptop
```
**Key Shortcuts during capture:**
- `1` : Save sample as ₹10
- `2` : Save sample as ₹20
- `3` : Save sample as ₹50
- `4` : Save sample as ₹100
- `5` : Save sample as ₹200
- `6` : Save sample as ₹500
- `7` : Save sample as ₹2000
- `0` or `F` : Save sample as Counterfeit / Fake note
- `B` : Burst mode (captures 5 consecutive frames)

---

### D. Model Training & Export

To retrain the MobileNetV2 classifier on your collected dataset:
```bash
python train_model.py --epochs 15 --batch-size 16
```
- Includes automatic synthetic dataset bootstrapping if folders are empty.
- Evaluates validation accuracy, precision, recall, and F1-score.
- Saves the confusion matrix heatmap to `models/confusion_matrix.png`.
- Exports native `.keras`, legacy `.h5`, and quantized `.tflite` models.

---

## Authentication Pipeline & Security Features

| Security Feature | Inspection Method | Criteria for Genuine Note |
|---|---|---|
| **Denomination & Color** | HSV Histogram Comparison | Matches RBI color signatures (e.g. ₹500 Stone Grey, ₹2000 Magenta, ₹50 Cyan Blue) |
| **Security Thread** | Vertical Hough Transform & Line Continuity | Continuous/windowed vertical line in 38%-49% width stripe with metallic reflectance shift |
| **Microprinting & Intaglio Sharpness** | Laplacian Variance & 2D FFT Spectral Energy | Raised intaglio ink produces high-frequency edge energy ($\ge 65.0$), counterfeit photocopies are blurred |
| **Mahatma Gandhi Watermark** | Gradient Standard Deviation in Oval ROI | Nuanced subtle multitone portrait gradients without opaque printed edges |
| **Deep Learning Classifier** | MobileNetV2 CNN Transfer Learning | Softmax probability over 8 classes (7 denominations + 1 fake class) |

### Hybrid Decision Formula

The final authentication score is computed as:
$$S_{hybrid} = w_{cnn} \cdot P_{cnn} + w_{feat} \cdot S_{feat}$$

Where:
- $w_{cnn} = 0.60$ and $w_{feat} = 0.40$
- **GENUINE**: $S_{hybrid} \ge 0.68$ and Security Thread / Color verified
- **FAKE**: $S_{hybrid} \le 0.40$ or counterfeit CNN probability $> 0.70$
- **UNCERTAIN**: In between; prompts the user to re-align or adjust lighting.

---

## Tips to Maximize Authentication Accuracy

1. **Illumination & Glare Prevention**:
   - Use diffuse, indirect lighting. Direct overhead LEDs can cause harsh specular reflections.
   - For high-grade banknote validation, position a secondary light source **behind** the note to illuminate the Mahatma Gandhi watermark and windowed security thread.
2. **Optimal Camera Distance**:
   - Maintain a distance of **15 cm to 25 cm** between the camera lens and the banknote.
   - The note should occupy at least 60% of the camera field of view for high-frequency microprint verification.
3. **Contrast Background**:
   - Place the currency note on a matte dark or contrasting background (e.g., black desk mat) so the automatic edge detector can accurately segment the four corners.
4. **UV / Infrared Illumination (Optional Hardware Upgrade)**:
   - Genuine Indian currency notes feature fluorescent fibers and UV ink patches that glow under **365 nm UV light**.
   - You can mount a 365 nm UV LED strip next to the ESP32-CAM and trigger it via GPIO to verify UV-reactive numismatics.

---

## License & Credits

Developed as part of the **AI-Based Smart Currency Authentication & Camera Stream System**. Designed for edge deployment, embedded robotics, and accessibility for visually impaired individuals.
