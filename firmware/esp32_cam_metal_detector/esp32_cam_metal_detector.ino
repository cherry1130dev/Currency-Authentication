/*
  AI-Based Smart Currency Authentication & Metal Detection System
  ESP32-CAM Firmware (AI-Thinker Board)
  
  Features:
    - High-frame-rate MJPEG Video Streaming server on Port 81 (/stream)
    - Real-time Metal Detection Sensor reading on GPIO 13
    - RESTful JSON status endpoint on Port 80 (/metal)
    - Automatic Audio/Visual Alert: Active Buzzer (GPIO 14) & Built-in Flash/Red LED
    - Serial Telemetry stream for direct USB-UART operation
    
  WIRING GUIDE:
  =============================================================================
  1. Metal Detector Module (e.g. Inductive Proximity LJ12A3-4-Z/BX or Coil Module):
     - VCC        -> 5V (or external 6-12V with common ground if industrial sensor)
     - GND        -> ESP32-CAM GND
     - OUT / D0   -> ESP32-CAM GPIO 13 (with 10k pull-up resistor to 3.3V if open-collector)
     
  2. Active Buzzer Module:
     - POSITIVE (+) -> ESP32-CAM GPIO 14
     - NEGATIVE (-) -> ESP32-CAM GND
     
  3. FTDI Programmer / USB-to-UART (for uploading sketch):
     - FTDI TX     -> ESP32-CAM U0R (GPIO 3)
     - FTDI RX     -> ESP32-CAM U0T (GPIO 1)
     - FTDI 5V     -> ESP32-CAM 5V pin (use solid 5V >= 1.5A power supply!)
     - FTDI GND    -> ESP32-CAM GND
     - ESP32 GPIO 0-> Connect to GND during flashing; disconnect & press Reset for run mode.
  =============================================================================
*/

#include "esp_camera.h"
#include <WiFi.h>
#include "esp_timer.h"
#include "img_converters.h"
#include "fb_gfx.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include "esp_http_server.h"

#include "camera_pins.h"

// ==========================================
// WIFI CREDENTIALS (CHANGE TO YOUR NETWORK)
// ==========================================
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// Global HTTP Server instances
httpd_handle_t stream_httpd = NULL;
httpd_handle_t camera_httpd = NULL;

// Sensor State
volatile bool metalDetected = false;
volatile int metalAnalogVal = 0;
unsigned long lastSensorPollTime = 0;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// MJPEG Stream Handler (Port 81: /stream)
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t * fb = NULL;
  esp_err_t res = ESP_OK;
  size_t _jpg_buf_len = 0;
  uint8_t * _jpg_buf = NULL;
  char * part_buf[64];

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[ERROR] Camera frame capture failed");
      res = ESP_FAIL;
    } else {
      _jpg_buf_len = fb->len;
      _jpg_buf = fb->buf;
    }

    if (res == ESP_OK) {
      size_t hlen = snprintf((char *)part_buf, 64, _STREAM_PART, _jpg_buf_len);
      res = httpd_resp_send_chunk(req, (const char *)part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)_jpg_buf, _jpg_buf_len);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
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

// REST JSON Status Handler (Port 80: /metal)
static esp_err_t metal_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char json_resp[128];
  snprintf(json_resp, sizeof(json_resp),
    "{\"metal_detected\":%s,\"analog_val\":%d,\"status\":\"%s\"}",
    metalDetected ? "true" : "false",
    metalAnalogVal,
    metalDetected ? "ALERT" : "NORMAL"
  );

  return httpd_resp_send(req, json_resp, strlen(json_resp));
}

// Root page
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  const char* html = 
    "<html><head><title>ESP32-CAM Currency & Metal Sensor</title></head>"
    "<body style='font-family:sans-serif; text-align:center; padding:2rem;'>"
    "<h2>AI Smart Currency & Metal Detection ESP32-CAM Node</h2>"
    "<p><a href=':81/stream'>MJPEG Video Stream (:81/stream)</a></p>"
    "<p><a href='/metal'>JSON Metal Telemetry (/metal)</a></p>"
    "</body></html>";
  return httpd_resp_send(req, html, strlen(html));
}

void startCameraServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;

  httpd_uri_t index_uri = {
    .uri       = "/",
    .method    = HTTP_GET,
    .handler   = index_handler,
    .user_ctx  = NULL
  };

  httpd_uri_t metal_uri = {
    .uri       = "/metal",
    .method    = HTTP_GET,
    .handler   = metal_handler,
    .user_ctx  = NULL
  };

  httpd_uri_t stream_uri = {
    .uri       = "/stream",
    .method    = HTTP_GET,
    .handler   = stream_handler,
    .user_ctx  = NULL
  };

  // Start Status server on port 80
  if (httpd_start(&camera_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &metal_uri);
    Serial.println("[INFO] HTTP server started on port 80 (/metal)");
  }

  // Start Stream server on port 81
  config.server_port = 81;
  config.ctrl_port = config.ctrl_port + 1;
  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    Serial.println("[INFO] Stream server started on port 81 (/stream)");
  }
}

void setup() {
  // Disable brownout detector to prevent reboot on camera power spikes
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  Serial.setDebugOutput(false);
  Serial.println("\n--- AI-Thinker ESP32-CAM Currency & Metal System Booting ---");

  // Configure Metal Sensor & Alert Pins
  pinMode(METAL_SENSOR_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(ONBOARD_LED_PIN, OUTPUT);
  pinMode(FLASH_LED_PIN, OUTPUT);

  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(ONBOARD_LED_PIN, HIGH); // Builtin LED is Active LOW (HIGH = OFF)
  digitalWrite(FLASH_LED_PIN, LOW);

  // Configure Camera
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size = FRAMESIZE_VGA;  // 640x480 for fast, clean streaming
    config.jpeg_quality = 12;           // Lower number = higher quality (10-63)
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_CIF;  // 400x296
    config.jpeg_quality = 15;
    config.fb_count = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERROR] Camera init failed with error 0x%x\n", err);
    return;
  }
  Serial.println("[INFO] Camera initialized successfully.");

  // Connect to Wi-Fi
  Serial.printf("Connecting to Wi-Fi SSID: %s\n", ssid);
  WiFi.begin(ssid, password);
  int retryCount = 0;
  while (WiFi.status() != WL_CONNECTED && retryCount < 25) {
    delay(500);
    Serial.print(".");
    retryCount++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[SUCCESS] Wi-Fi Connected!");
    Serial.print("Camera Stream URL: http://");
    Serial.print(WiFi.localIP());
    Serial.println(":81/stream");
    Serial.print("Metal Sensor JSON: http://");
    Serial.print(WiFi.localIP());
    Serial.println("/metal");

    startCameraServer();
  } else {
    Serial.println("\n[WARN] Wi-Fi connection timed out. Falling back to Serial output mode.");
  }
}

void loop() {
  unsigned long now = millis();
  if (now - lastSensorPollTime >= 100) {
    lastSensorPollTime = now;

    // Read inductive metal sensor (Active LOW when metal detected on typical NPN sensors)
    int sensorRaw = digitalRead(METAL_SENSOR_PIN);
    bool detected = (sensorRaw == LOW);

    metalDetected = detected;
    metalAnalogVal = sensorRaw;

    // Trigger Buzzer and LED if metal is detected
    if (detected) {
      digitalWrite(BUZZER_PIN, HIGH);
      digitalWrite(ONBOARD_LED_PIN, LOW);   // Turn ON red LED
      digitalWrite(FLASH_LED_PIN, HIGH);   // Flash spotlight
      Serial.println("METAL:1");
    } else {
      digitalWrite(BUZZER_PIN, LOW);
      digitalWrite(ONBOARD_LED_PIN, HIGH);  // Turn OFF red LED
      digitalWrite(FLASH_LED_PIN, LOW);
      Serial.println("METAL:0");
    }
  }
}
