/*
  =============================================================================
  AI SMART CURRENCY AUTHENTICATOR
  AI-Thinker ESP32-CAM Dedicated Video Streamer (ESP32-CAM-MB Shield Edition)
  =============================================================================

  Special handling for ESP32-CAM-MB programmer boards:
    1. Built-in I2C Scanner to test camera sensor ribbon connection on boot
    2. Automatic DRAM-safe single buffer for boards WITHOUT PSRAM
    3. Flash LED (GPIO 4) turns ON after camera init to avoid voltage sag
    4. Hardware camera PWDN power-up sequence
  =============================================================================
*/

#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "fb_gfx.h"
#include "img_converters.h"
#include "soc/rtc_cntl_reg.h"
#include "soc/soc.h"
#include <WiFi.h>
#include <Wire.h>

#include "camera_pins.h"

// ==========================================
// 1. WI-FI CREDENTIALS (CHANGE TO YOUR NETWORK)
// ==========================================
const char *ssid = "Device";
const char *password = "123456789";

// Global HTTP Server instances
httpd_handle_t stream_httpd = NULL;
httpd_handle_t camera_httpd = NULL;

// Flash LED state tracker (starts OFF; controlled via Web Dashboard)
bool flashState = false;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART =
    "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// ==========================================
// 2. HTTP HANDLERS
// ==========================================

// MJPEG Stream Handler (Port 81: /stream)
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  size_t _jpg_buf_len = 0;
  uint8_t *_jpg_buf = NULL;
  char *part_buf[64];
  bool is_converted = false;

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK)
    return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[ERROR] Frame grab failed");
      res = ESP_FAIL;
    } else {
      if (fb->format != PIXFORMAT_JPEG) {
        is_converted = frame2jpg(fb, 75, &_jpg_buf, &_jpg_buf_len);
        if (!is_converted) {
          Serial.println("[ERROR] Software JPEG compression failed");
          res = ESP_FAIL;
        }
      } else {
        _jpg_buf_len = fb->len;
        _jpg_buf = fb->buf;
      }
    }

    if (res == ESP_OK) {
      size_t hlen = snprintf((char *)part_buf, 64, _STREAM_PART, _jpg_buf_len);
      res = httpd_resp_send_chunk(req, (const char *)part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)_jpg_buf, _jpg_buf_len);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY,
                                  strlen(_STREAM_BOUNDARY));
    }

    if (is_converted && _jpg_buf) {
      free(_jpg_buf);
      _jpg_buf = NULL;
      is_converted = false;
    }

    if (fb) {
      esp_camera_fb_return(fb);
      fb = NULL;
      _jpg_buf = NULL;
    } else if (res != ESP_OK) {
      break;
    }
  }
  return res;
}

// Single Snapshot Handler (Port 80: /capture)
static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  uint8_t *_jpg_buf = NULL;
  size_t _jpg_buf_len = 0;
  bool is_converted = false;

  if (fb->format != PIXFORMAT_JPEG) {
    is_converted = frame2jpg(fb, 75, &_jpg_buf, &_jpg_buf_len);
  } else {
    _jpg_buf = fb->buf;
    _jpg_buf_len = fb->len;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition",
                     "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char *)_jpg_buf, _jpg_buf_len);

  if (is_converted && _jpg_buf) {
    free(_jpg_buf);
  }
  esp_camera_fb_return(fb);
  return res;
}

// Flash LED Control Handler (Port 80: /flash?state=1 or /flash?state=0)
static esp_err_t flash_handler(httpd_req_t *req) {
  char buf[32];
  size_t buf_len = sizeof(buf);
  bool turn_on = true;

  if (httpd_req_get_url_query_str(req, buf, buf_len) == ESP_OK) {
    char param[16];
    if (httpd_query_key_value(buf, "state", param, sizeof(param)) == ESP_OK) {
      if (strcmp(param, "0") == 0 || strcasecmp(param, "off") == 0) {
        turn_on = false;
      }
    }
  } else {
    turn_on = !flashState;
  }

  flashState = turn_on;
  digitalWrite(FLASH_LED_PIN, turn_on ? HIGH : LOW);
  Serial.printf("[INFO] Flash LED set to: %s\n", turn_on ? "ON" : "OFF");

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  const char *resp = turn_on ? "{\"flash\":\"ON\"}" : "{\"flash\":\"OFF\"}";
  return httpd_resp_send(req, resp, strlen(resp));
}

// Status Page (Port 80: /)
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  const char *html =
      "<!DOCTYPE html><html><head><title>ESP32-CAM Currency Streamer</title>"
      "<meta name='viewport' content='width=device-width, initial-scale=1'>"
      "<style>body{background:#0e131b;color:#e2e8f0;font-family:sans-serif;"
      "text-align:center;padding:2rem;}"
      ".btn{display:inline-block;padding:12px "
      "20px;margin:8px;background:#0284c7;color:white;text-decoration:none;"
      "border-radius:6px;font-weight:bold;}"
      ".btn-off{background:#475569;}"
      ".card{background:#1a2230;border:1px solid "
      "#334155;border-radius:12px;padding:24px;max-width:580px;margin:auto;box-"
      "shadow:0 8px 24px rgba(0,0,0,0.4);}"
      "</style></head><body>"
      "<div class='card'>"
      "<h2>AI Smart Currency - ESP32-CAM Streamer Node</h2>"
      "<p>Dedicated high-performance camera streaming node for AI "
      "authentication.</p>"
      "<p><a class='btn' href='#' "
      "onclick=\"window.open('http://'+location.hostname+':81/"
      "stream','_blank');return false;\">Open Live Stream (:81/stream)</a></p>"
      "<p><a class='btn' href='/capture' target='_blank'>Capture Still Frame "
      "(/capture)</a></p>"
      "<p style='margin-top:20px; font-weight:bold;'>Flash Spotlight "
      "Control:</p>"
      "<p><a class='btn' href='/flash?state=1'>Turn Flash ON</a> <a class='btn "
      "btn-off' href='/flash?state=0'>Turn Flash OFF</a></p>"
      "</div></body></html>";
  return httpd_resp_send(req, html, strlen(html));
}

// Redirect /stream on port 80 -> port 81 /stream so /flash & /capture stay free
static esp_err_t stream_redirect_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  const char *html =
      "<!DOCTYPE html><html><body><script>"
      "window.location.replace('http://'+location.hostname+':81/stream');"
      "</script>Redirecting to stream on port 81...</body></html>";
  return httpd_resp_send(req, html, strlen(html));
}

void startCameraServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;

  httpd_uri_t index_uri = {.uri = "/",
                           .method = HTTP_GET,
                           .handler = index_handler,
                           .user_ctx = NULL};
  httpd_uri_t capture_uri = {.uri = "/capture",
                             .method = HTTP_GET,
                             .handler = capture_handler,
                             .user_ctx = NULL};
  httpd_uri_t flash_uri = {.uri = "/flash",
                           .method = HTTP_GET,
                           .handler = flash_handler,
                           .user_ctx = NULL};
  httpd_uri_t stream_redirect_uri = {.uri = "/stream",
                                     .method = HTTP_GET,
                                     .handler = stream_redirect_handler,
                                     .user_ctx = NULL};
  httpd_uri_t stream_uri = {.uri = "/stream",
                            .method = HTTP_GET,
                            .handler = stream_handler,
                            .user_ctx = NULL};
  httpd_uri_t stream_root_uri = {.uri = "/",
                                 .method = HTTP_GET,
                                 .handler = stream_handler,
                                 .user_ctx = NULL};

  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &capture_uri);
    httpd_register_uri_handler(camera_httpd, &flash_uri);
    httpd_register_uri_handler(camera_httpd, &stream_redirect_uri);
    Serial.println("[INFO] Control HTTP server started on port 80.");
  }

  config.server_port = 81;
  config.ctrl_port = config.ctrl_port + 1;
  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    httpd_register_uri_handler(stream_httpd, &stream_root_uri);
    Serial.println("[INFO] MJPEG Stream server started on port 81 (/stream).");
  }
}

// Diagnostic I2C SCCB Scanner to verify camera hardware connection
void testCameraHardwareConnection() {
  Serial.println("\n--- RUNNING CAMERA SENSOR HARDWARE PROBE (I2C SCCB) ---");
  Wire.begin(SIOD_GPIO_NUM, SIOC_GPIO_NUM, 100000);
  int detected = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    byte err = Wire.endTransmission();
    if (err == 0) {
      Serial.printf("  [HARDWARE PROBE] Device detected at I2C address: 0x%02X",
                    addr);
      if (addr == 0x30) {
        Serial.println(" -> OV2640 CAMERA SENSOR DETECTED!");
        detected++;
      } else if (addr == 0x21) {
        Serial.println(" -> OV7670 Sensor detected!");
        detected++;
      } else {
        Serial.println(" -> Peripheral device");
        detected++;
      }
    }
  }
  Wire.end();

  if (detected == 0) {
    Serial.println("  [HARDWARE ALERT] 0 Camera sensors responded on I2C pins "
                   "(SDA=26, SCL=27)!");
    Serial.println("  -> CAUSE: The camera ribbon cable is LOOSE, NOT SEATED, "
                   "or NOT LOCKED.");
    Serial.println("  -> FIX: Lift the black socket latch, insert ribbon "
                   "firmly, lock latch.");
  }
  Serial.println("-------------------------------------------------------\n");
}

// Helper to attempt esp_camera_init with given format, resolution, and XCLK
bool initCameraWithConfig(pixformat_t fmt, framesize_t fsize, int xclk_mhz,
                          uint8_t fb_cnt, camera_fb_location_t fb_loc) {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = xclk_mhz * 1000000;
  config.pixel_format = fmt;
  config.frame_size = fsize;
  config.jpeg_quality = 14;
  config.fb_count = fb_cnt;
  config.fb_location = fb_loc;
  config.grab_mode = (fb_cnt > 1) ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err == ESP_OK) {
    return true;
  }
  Serial.printf("[WARN] Camera init attempt failed (err=0x%x). Resetting "
                "camera state...\n",
                err);
  esp_camera_deinit();
  delay(80);
  return false;
}

// ==========================================
// 3. SETUP & INITIALIZATION
// ==========================================
void setup() {
  // Disable brownout detector to prevent restart during Wi-Fi transmission
  // bursts
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  Serial.setDebugOutput(false);
  delay(500);

  Serial.println("\n\n=======================================================");
  Serial.println(" AI-Thinker / HW-297C ESP32-CAM Video Streamer Booting ");
  Serial.println("=======================================================");

  // Initialize LEDs (Keep flash LED OFF during camera init to avoid voltage
  // sag)
  pinMode(ONBOARD_LED_PIN, OUTPUT);
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(ONBOARD_LED_PIN,
               HIGH); // Built-in Red LED is Active LOW (HIGH = OFF)
  digitalWrite(FLASH_LED_PIN, LOW);

  // Power-cycle Camera Sensor via PWDN pin (Active LOW to enable power)
  if (PWDN_GPIO_NUM != -1) {
    pinMode(PWDN_GPIO_NUM, OUTPUT);
    digitalWrite(PWDN_GPIO_NUM, HIGH);
    delay(40);
    digitalWrite(PWDN_GPIO_NUM, LOW);
    delay(40);
  }

  bool has_psram = psramFound();
  camera_fb_location_t fb_loc =
      has_psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  Serial.printf("[INFO] Free Heap at boot: %u bytes | PSRAM: %s\n",
                ESP.getFreeHeap(),
                has_psram ? "YES" : "NO (Internal DRAM mode)");

  // RHYX-M21-45 (GC2145) does NOT support hardware JPEG (0x106).
  // Initialize with PIXFORMAT_RGB565 FIRST (stream_handler uses frame2jpg() to
  // stream JPEG).
  bool cam_ok = false;

  if (has_psram) {
    Serial.println("[INFO] Trying RGB565 (QVGA 320x240) in PSRAM for "
                   "RHYX-M21-45 / GC2145...");
    cam_ok = initCameraWithConfig(PIXFORMAT_RGB565, FRAMESIZE_QVGA, 20, 1,
                                  CAMERA_FB_IN_PSRAM);
  }

  // Without PSRAM (HW-297C), try QQVGA (160x120 = 38KB) first or HQVGA if
  // memory fits cleanly
  if (!cam_ok) {
    Serial.println("[INFO] Trying RGB565 (QQVGA 160x120) DRAM-safe mode for "
                   "RHYX-M21-45 / GC2145...");
    cam_ok = initCameraWithConfig(PIXFORMAT_RGB565, FRAMESIZE_QQVGA, 16, 1,
                                  CAMERA_FB_IN_DRAM);
  }

  // Fallback YUV422 QQVGA
  if (!cam_ok) {
    Serial.println("[INFO] Retrying YUV422 (QQVGA 160x120) DRAM-safe mode...");
    cam_ok = initCameraWithConfig(PIXFORMAT_YUV422, FRAMESIZE_QQVGA, 16, 1,
                                  CAMERA_FB_IN_DRAM);
  }

  // Fallback JPEG (only if an OV2640 sensor is attached instead of RHYX-M21-45)
  if (!cam_ok) {
    Serial.println("[INFO] Retrying hardware JPEG fallback (OV2640)...");
    cam_ok =
        initCameraWithConfig(PIXFORMAT_JPEG, FRAMESIZE_QVGA, 16, 1, fb_loc);
  }

  if (!cam_ok) {
    Serial.println("\n[ERROR] All camera initialization attempts failed!");
    testCameraHardwareConnection();
    Serial.println("==========================================================="
                   "==============");
    Serial.println(" HOW TO FIX CAMERA INIT FAILURE ON HW-297C / ESP32-CAM-MB: "
                   "             ");
    Serial.println(" 1. RIBBON CABLE: Lift black socket latch, push camera "
                   "ribbon straight   ");
    Serial.println("    all the way in (gold contacts toward PCB), and snap "
                   "latch down.      ");
    Serial.println(" 2. ARDUINO IDE BOARD SETTING: Select 'AI Thinker "
                   "ESP32-CAM' in          ");
    Serial.println("    Tools -> Board -> esp32 (and enable PSRAM if option is "
                   "visible).     ");
    Serial.println(" 3. POWER: Plug USB cable directly into laptop port (not "
                   "unpowered hub). ");
    Serial.println("==========================================================="
                   "==============\n");
    return;
  }

  Serial.println("[SUCCESS] Camera sensor initialized successfully!");

  // Keep High-Power Flash LED OFF initially (toggle ON/OFF from Web Dashboard)
  digitalWrite(FLASH_LED_PIN, LOW);
  flashState = false;
  Serial.println("[HARDWARE] Flash LED (GPIO 4) initialized OFF (toggle from "
                 "Web Dashboard).");

  // Safely adjust camera sensor registers if supported by detected sensor
  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    Serial.printf("[INFO] Detected camera sensor PID: 0x%04X\n", s->id.PID);
    if (s->set_brightness)
      s->set_brightness(s, 1);
    if (s->set_contrast)
      s->set_contrast(s, 1);
    if (s->set_saturation)
      s->set_saturation(s, 0);
  }

  // Connect to Wi-Fi
  Serial.printf("Connecting to Wi-Fi SSID: %s\n", ssid);
  WiFi.begin(ssid, password);
  int retries = 0;
  while (WiFi.status() != WL_CONNECTED && retries < 30) {
    delay(400);
    Serial.print(".");
    retries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[SUCCESS] Connected to Wi-Fi!");
    Serial.print("Camera Stream URL: http://");
    Serial.print(WiFi.localIP());
    Serial.println(":81/stream");
    Serial.print("Capture Snapshot:  http://");
    Serial.print(WiFi.localIP());
    Serial.println("/capture");
    Serial.print("Flash Control URL: http://");
    Serial.print(WiFi.localIP());
    Serial.println("/flash?state=1 (or 0)");

    startCameraServer();

    // Quick indicator blink on onboard LED
    digitalWrite(ONBOARD_LED_PIN, LOW);
    delay(200);
    digitalWrite(ONBOARD_LED_PIN, HIGH);
  } else {
    Serial.println(
        "\n[WARN] Wi-Fi connection timed out. Check SSID / Password.");
  }
}

void loop() { delay(1000); }
