# Hardware Architecture & Wiring Guide: ESP32-CAM Live Video Streamer

This guide details the hardware specifications, FTDI wiring, power requirements, and flashing steps to set up the **AI-Thinker ESP32-CAM** as a dedicated high-speed video streamer for the **AI Smart Currency Authenticator & Web Dashboard**.

---

## 1. System Architecture

```
+─────────────────────────────────────────────────────────────────────────────+
|                         CAMERA STREAMING ARCHITECTURE                       |
|                                                                             |
|  [AI-Thinker ESP32-CAM]                                                     |
|  - OV2640 2 Megapixel CMOS Sensor                                           |
|  - High-Power Flash Spotlight (GPIO 4) turns ON automatically at power-on    |
|  - 640x480 (VGA) @ 25-30 FPS MJPEG Streamer                                 |
|  - Port 81: High-Speed Multipart Stream (/stream)                           |
|  - Port 80: Still Snapshot Frame (/capture) & Flash Control (/flash)        |
|                                │                                            |
|                                │ (Wi-Fi 802.11 b/g/n)                       |
|                                ▼                                            |
|  [Central Python Engine & Flask Web Dashboard]                              |
|  - capture.py: Zero-lag background frame grabber                            |
|  - preprocess.py: Edge detection & 4-point perspective rectifying warp      |
|  - predict.py: MobileNetV2 Deep Learning + Classical CV features            |
|  - dashboard.py: Glassmorphism live video stream at http://localhost:5000   |
+─────────────────────────────────────────────────────────────────────────────+
```

---

## 2. Bill of Materials (BOM)

| Component | Quantity | Purpose | Approximate Cost |
|---|---|---|---|
| **AI-Thinker ESP32-CAM with OV2640** | 1 | High-definition live video capture of currency notes | ~$5 - $7 |
| **FTDI USB-to-TTL Adapter** *(FT232RL or CH340)* | 1 | Uploading firmware and serial monitoring | ~$2 - $3 |
| **5V 2A Power Supply or Micro-USB Power Shield** | 1 | Stable 5V power supply (prevents brownouts) | ~$3 |
| **Jumper Wires & Breadboard** | 1 set | Wiring FTDI programmer to ESP32-CAM | ~$1 |

---

## 3. ESP32-CAM Pinout & Wiring Connections

### A. AI-Thinker ESP32-CAM Module Pinout

```
                           AI-THINKER ESP32-CAM
                             +──────────────+
                       5V ───| 1         16 |─── GND
                      GND ───| 2         15 |─── GPIO 12 (IO12)
             (U0R) GPIO 3 ───| 3         14 |─── GPIO 13 (IO13)
             (U0T) GPIO 1 ───| 4         13 |─── GPIO 15 (IO15)
                   GPIO 4 ───| 5  [OV2640]  12 |─── GPIO 14 (IO14)
                   GPIO 0 ───| 6  [CAMERA]  11 |─── GPIO 2  (IO2)
                   GPIO 2 ───| 7         10 |─── GPIO 4  (Flash LED)
                  GPIO 16 ───| 8          9 |─── 3V3
                             +──────────────+
```

---

### B. FTDI Programmer Wiring (For Flashing Firmware)

| FTDI Programmer Pin | ESP32-CAM Pin | Purpose |
|---|---|---|
| **VCC (5V)** | **5V Pin** | Power Supply (Ensure FTDI jumper is set to **5V**, not 3.3V) |
| **GND** | **GND Pin** | Common Ground |
| **TXD** | **U0R (GPIO 3)** | UART RX |
| **RXD** | **U0T (GPIO 1)** | UART TX |
| **GND** | **GPIO 0** | **MUST bridge GPIO 0 to GND during flashing!** |

> [!IMPORTANT]
> **Boot Mode Switch**:
> 1. To flash code: **Connect GPIO 0 to GND** and press the **RST** button on the bottom of the ESP32-CAM.
> 2. To run code: **Disconnect GPIO 0 from GND** and press the **RST** button.

---

## 4. Step-by-Step Flashing Instructions

1. **Open Arduino IDE** (v1.8.x or v2.x).
2. Open **File** -> **Preferences** and add the ESP32 Board URL to **Additional Boards Manager URLs**:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
3. Go to **Tools** -> **Board** -> **Boards Manager**, search for `esp32` by Espressif Systems, and click **Install**.
4. Open the project firmware:
   `firmware/esp32_cam/esp32_cam.ino`
5. Edit your Wi-Fi credentials in `esp32_cam.ino`:
   ```cpp
   const char* ssid = "YOUR_WIFI_SSID";
   const char* password = "YOUR_WIFI_PASSWORD";
   ```
6. Configure the **Tools** menu settings:
   - **Board**: `AI Thinker ESP32-CAM`
   - **CPU Frequency**: `240MHz (WiFi/BT)`
   - **Flash Frequency**: `80MHz`
   - **Flash Mode**: `QIO`
   - **Partition Scheme**: `Huge APP (3MB No OTA/1MB SPIFFS)`
   - **Core Debug Level**: `None`
   - **PSRAM**: `Enabled`
   - **Port**: Select your FTDI COM port (e.g., `COM3`, `COM4`, etc.)
7. Ensure **GPIO 0 is connected to GND**, press the **RST** button on the ESP32-CAM once, and click **Upload** (Arrow icon).
8. Once `Done uploading` appears:
   - Disconnect **GPIO 0 from GND**.
   - Press the **RST** button once to boot the camera.
   - Open the **Serial Monitor** at **115200 baud** to see the assigned IP address:
     ```
     [SUCCESS] Connected to Wi-Fi!
     Camera Stream URL: http://192.168.1.100:81/stream
     Capture Snapshot:  http://192.168.1.100/capture
     ```

---

## 5. Streaming Live Video in Dashboard & Desktop App

Once flashed, start the dashboard or desktop application:

### Launch Web Dashboard:
```bash
# Stream from ESP32-CAM to modern web dashboard:
python dashboard.py --source esp32 --url http://192.168.1.100:81/stream --port 5000
```
Open your browser at `http://localhost:5000` to view the live video feed, real-time AI security checks, and authentication logs.

### Launch Real-Time Desktop HUD:
```bash
python app.py --source esp32 --url http://192.168.1.100:81/stream
```

### Fallback to Laptop Webcam:
```bash
python dashboard.py --source laptop --cam-index 0 --port 5000
```

---

## 6. Troubleshooting & Power Tips

| Problem | Cause | Solution |
|---|---|---|
| **Brownout detector was triggered (constant reboot)** | Insufficient current on 5V supply during Wi-Fi transmission bursts | Use a 5V >= 1.5A dedicated adapter. Add a 100µF capacitor across the 5V and GND pins. |
| **Camera init failed with error 0x20003** | OV2640 ribbon cable is loose or PSRAM is disabled | Gently unclip the camera FPC socket, reseat the ribbon cable firmly, and ensure `PSRAM: Enabled` in Arduino IDE. |
| **A fatal error occurred: Failed to connect to ESP32** | GPIO 0 is not grounded or serial TX/RX are swapped | Ensure GPIO 0 is grounded, check that FTDI TX -> ESP32 U0R and FTDI RX -> ESP32 U0T. Press RST right before upload. |
| **Video feed shows latency or lag** | OpenCV frame buffer queue filling up | The system uses `capture.py`'s threaded zero-lag grabber with `CAP_PROP_BUFFERSIZE = 1` to guarantee instant real-time frames. |
