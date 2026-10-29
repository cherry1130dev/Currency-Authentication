#ifndef CAMERA_PINS_H
#define CAMERA_PINS_H

// Pin definition for AI-THINKER ESP32-CAM Module
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// Hardware Peripheral Pins on ESP32-CAM (Free when SD-card is unmounted)
#define METAL_SENSOR_PIN  13    // Digital Input for Inductive / Coil Sensor
#define BUZZER_PIN        14    // Active Buzzer / Warning Beeper Output
#define ONBOARD_LED_PIN   33    // Built-in Red Indicator LED (Active LOW)
#define FLASH_LED_PIN      4    // On-board High-Power White Flash LED

#endif // CAMERA_PINS_H
