# AI-Based Smart Currency Authentication & Metal Detection System

An edge computer vision and embedded IoT system designed to verify the authenticity of Indian Currency Notes (₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000), detect counterfeit signatures in real time, integrate hardware metal detection sensors, provide voice accessibility for visually impaired users, and stream live telemetry to a modern web dashboard.

---

## Key Highlights

- **Dual Video Stream Architecture**: Switch seamlessly between a local laptop/USB webcam and an AI-Thinker ESP32-CAM MJPEG stream (`http://<ESP32_IP>:81/stream`) with auto-reconnection and zero-lag frame buffering.
- **Hybrid AI Decision Engine**: Blends deep learning (**MobileNetV2** transfer learning) with classical computer vision security checks (Security Thread Hough detection, Intaglio microprinting sharpness, Watermark gradient variance, and HSV denomination color matching).
- **Embedded Metal Detection Integration**: Reads an inductive proximity sensor or search coil on the ESP32-CAM GPIO 13, triggers hardware alerts (buzzer & LED), and overlays alerts in real time.
- **Audio Feedback for Visually Impaired Users**: Low-latency, non-blocking voice synthesizer announces denomination and counterfeit status with intelligent debouncing.
- **Modern Web Dashboard**: Flask web interface with live MJPEG camera feed, real-time security feature checklist gauges, and historical CSV scan export.
- **Edge Deployment Ready**: Saves and converts trained models to both native Keras (`.keras`/`.h5`) and quantized **TensorFlow Lite (`.tflite`)** for low-power microcontrollers, Raspberry Pi, or edge gateways.

---

## Project Structure

```
currency_authenticator/
├── config.py                  # Source selection, URLs, thresholds, and color specs
├── capture.py                 # Unified capture (ESP32 stream + webcam, auto-reconnect, zero-lag grabber)
├── preprocess.py              # Contour detection, specular glare reduction, and 4-point perspective warp
├── features.py                # Classical CV: HSV histogram, vertical Hough thread, watermark, Laplacian/FFT sharpness, LBP texture, ORB
├── train_model.py             # MobileNetV2 transfer learning, data augmentation, confusion matrix, .h5 and .tflite export
├── predict.py                 # Hybrid inference engine: weighted CNN confidence + classical feature scores
├── app.py                     # Main real-time HUD loop with bounding box, security checklist, and metal alerts
├── voice.py                   # Asynchronous text-to-speech assistant for visually impaired users
├── metal_detector.py          # ESP32 HTTP (/metal) and USB serial client with simulation override
├── collect_data.py            # Interactive keypress dataset collection and burst capture tool
├── dashboard.py               # Flask web dashboard with live video stream and REST telemetry API
├── test_system.py             # End-to-end automated verification test suite
├── templates/
│   └── index.html             # Glassmorphism dark-mode web dashboard UI
├── firmware/
│   └── esp32_cam_metal_detector/
│       ├── esp32_cam_metal_detector.ino  # ESP32-CAM Arduino sketch (Wi-Fi, /stream on 81, /metal on 80)
│       └── camera_pins.h                 # AI-Thinker pin definitions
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
├── requirements.txt
└── README.md
```

---

## Hardware Architecture & ESP32-CAM Wiring

### AI-Thinker ESP32-CAM Pinout Map

| Module Pin | Function | Connects To | Notes |
|---|---|---|---|
| **5V** | System Power | External 5V DC (>= 1.5A) | Camera requires peak currents during Wi-Fi bursts |
| **GND** | Ground | Common Circuit Ground | Connect ground of ESP32, FTDI, and sensors |
| **GPIO 13** | Metal Sensor Input | Sensor Output (D0 / Signal) | Uses internal pull-up (`INPUT_PULLUP`). Active LOW. |
| **GPIO 14** | Alert Buzzer | Active Buzzer (+) Pin | Driven HIGH when metal or counterfeit detected |
| **GPIO 4** | White Spotlight LED | On-board Flash LED | Software controllable for high-illumination inspection |
| **GPIO 33** | Status Indicator LED | On-board Red LED | Active LOW indicator |
| **U0R (GPIO 3)** | UART RX | FTDI TX Pin | Used for programming and USB-Serial output |
| **U0T (GPIO 1)** | UART TX | FTDI RX Pin | Used for programming and USB-Serial output |
| **GPIO 0** | Boot Mode | Connect to GND to flash | Disconnect for normal execution |

### Flashing the ESP32-CAM Firmware

1. Install the **ESP32 Board Support Package** in the Arduino IDE (`https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`).
2. Open `firmware/esp32_cam_metal_detector/esp32_cam_metal_detector.ino`.
3. Update your Wi-Fi credentials:
   ```cpp
   const char* ssid = "YOUR_WIFI_SSID";
   const char* password = "YOUR_WIFI_PASSWORD";
   ```
4. In the Arduino IDE menu:
   - **Board**: `AI Thinker ESP32-CAM`
   - **CPU Frequency**: `240MHz (WiFi/BT)`
   - **Flash Frequency**: `80MHz`
   - **Flash Mode**: `QIO`
   - **Partition Scheme**: `Huge APP (3MB No OTA/1MB SPIFFS)`
   - **PSRAM**: `Enabled`
5. Connect **GPIO 0 to GND**, press the **RST** button on the ESP32-CAM, and click **Upload**.
6. Once uploaded, **disconnect GPIO 0 from GND** and press **RST**. Open the Serial Monitor at `115200` baud to view the assigned IP address:
   ```
   Camera Stream URL: http://192.168.1.100:81/stream
   Metal Sensor JSON: http://192.168.1.100/metal
   ```

---

## Software Installation & Quickstart

### 1. Prerequisites
- Python 3.10+ (Python 3.10 or 3.12 recommended for TensorFlow)
- Git

### 2. Environment Setup

```bash
# Clone or navigate to the project directory
cd "Currency Authentication"

# Create and activate virtual environment
python -m venv venv

# Windows
.\venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Verify System

Run the automated verification suite:
```bash
python test_system.py
```

---

## Running the Applications

### A. Main Real-Time Desktop Application (OpenCV HUD)

#### Run with Laptop / USB Webcam:
```bash
python app.py --source laptop
```

#### Run with ESP32-CAM MJPEG Stream:
```bash
python app.py --source esp32 --url http://192.168.1.100:81/stream --metal-url http://192.168.1.100/metal
```

#### Key Controls inside HUD Window:
- `Q` or `ESC`: Quit application
- `V`: Toggle voice audio synthesizer on / off
- `M`: Toggle simulated metal detector sensor (ideal for testing alerts without hardware)
- `D`: Toggle debug edge mask & contour analysis window
- `S`: Save instantaneous snapshot with HUD annotations

---

### B. Web Dashboard

Launch the web dashboard on port 5000:
```bash
# Using laptop webcam
python dashboard.py --source laptop --port 5000

# Using ESP32-CAM stream
python dashboard.py --source esp32 --url http://192.168.1.100:81/stream --port 5000
```
Open your browser and navigate to: **`http://localhost:5000`**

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
| **Metal Detector Sensor** | Hardware Inductive Probe / Search Coil | Detects metal foil, security strips, or concealed counterfeit coins |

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

Developed as part of the **AI-Based Smart Currency Authentication & Metal Detection System**. Designed for edge deployment, embedded robotics, and accessibility for visually impaired individuals.
