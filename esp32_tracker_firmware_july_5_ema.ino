// ============================================================
// esp32_tracker_firmware.ino
//
// Hệ thống bám mục tiêu tự động: ESP32-S3 và camera OV5640.
//
// Các nhiệm vụ FreeRTOS:
//   1. CameraStreamTask: Phát luồng video qua giao thức HTTP cổng 80
//   2. UdpControlTask: Nhận gói tin điều khiển cổng 8888
//   3. ServoUpdateTask: Phát tín hiệu điều khiển servo
//
// Cấu hình chân Servo:
//   GPIO 41: Servo ngang (PAN)
//   GPIO 42: Servo dọc (TILT)
// ============================================================

#include "Arduino.h"
#include "WiFi.h"
#include "app_httpd.h"
#include "camera_pins_s3.h"
#include "driver/gpio.h"
#include "esp_camera.h"
#include "udp_control.h"
#include <ESP32Servo.h>
#include <Preferences.h>

// ---- Cấu hình Wi-Fi ----
#define USE_AP_MODE  1 // Đặt thành 1 để tự phát Wi-Fi (AP Mode), 0 để kết nối mạng Wi-Fi có sẵn (STA Mode)

#define WIFI_SSID "PHAM HIEN"
#define WIFI_PASSWORD "0353950060"

#define AP_SSID "ESP32_Tracker_AP"
#define AP_PASSWORD "12345678"
#define AP_CHANNEL 1

#define PAN_SERVO_PIN 41
#define TILT_SERVO_PIN 42

// ---- Đối tượng điều khiển Servo ----
static Servo panServo;
static Servo tiltServo;

// ---- FreeRTOS task handles ----
static TaskHandle_t xCameraTask = NULL;
static TaskHandle_t xUdpTask = NULL;
static TaskHandle_t xServoTask = NULL;

// ---- Servo Update Task ----
// Ghi góc xoay ra servo và tự động ngắt nguồn (detach) khi không có tín hiệu để
// bảo vệ động cơ.
static void servoUpdateTask(void *pvParameters) {
  bool attached = false;
  uint8_t last_pan = 255;
  uint8_t last_tilt = 255;

  Serial.println("[SERVO] Servo update task started");

  while (true) {
    uint32_t last_time = g_servo_state.last_packet_time;
    uint32_t now = millis();

    // Ngắt điện servo nếu:
    // 1. UDP đang tắt (last_time == 0)
    // 2. Quá 2 giây không nhận bất kỳ gói tin UDP nào (now - last_time > 2000)
    if (last_time == 0 || (now - last_time > 2000)) {
      if (attached) {
        panServo.detach();
        tiltServo.detach();
        attached = false;

        // Lưu góc servo vào Flash khi ngắt nguồn bám đuổi
        Preferences prefs;
        prefs.begin("servo", false);
        prefs.putUChar("pan", g_servo_state.pan_angle);
        prefs.putUChar("tilt", g_servo_state.tilt_angle);
        prefs.end();

        last_pan = 255;
        last_tilt = 255;
        Serial.println("[SERVO-PROTECT] Ngắt điện servo bảo vệ động cơ & Lưu "
                       "góc vào Flash.");
      }
    } else {
      // Có tín hiệu điều khiển di chuyển mới: cấp điện hoạt động cho servo
      if (!attached) {
        panServo.attach(PAN_SERVO_PIN, 500, 2400);
        tiltServo.attach(TILT_SERVO_PIN, 500, 2400);
        attached = true;
        Serial.println("[SERVO-PROTECT] Cấp điện hoạt động cho servo.");
      }

      uint8_t pan = g_servo_state.pan_angle;
      uint8_t tilt = g_servo_state.tilt_angle;

      if (pan != last_pan) {
        panServo.write(pan);
        last_pan = pan;
      }
      if (tilt != last_tilt) {
        tiltServo.write(tilt);
        last_tilt = tilt;
      }
    }

    vTaskDelay(pdMS_TO_TICKS(20)); // Cập nhật với chu kỳ 20ms (50Hz)
  }
}

// ---- Camera Stream Task ----
static void cameraStreamTask(void *pvParameters) {
  Serial.println("[CAM] Camera stream task started");
  startCameraServer();
  vTaskDelete(NULL);
}

// ---- Khởi tạo cấu hình Camera ----
static bool initCamera() {
  camera_config_t config;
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
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 24000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_VGA;
  config.jpeg_quality = 16;
  config.fb_count = 2;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = CAMERA_FB_IN_PSRAM;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] ERROR: Camera init failed (0x%x)\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_framesize(s, FRAMESIZE_VGA);
    s->set_quality(s, 12);
    s->set_brightness(s, 1);
    s->set_saturation(s, 0);
    Serial.println("[CAM] OV5640 sensor configured: VGA 640x480");
  }
  return true;
}

// ---- Khởi tạo cấu hình Servo ----
static void initServos() {
  Serial.println("[SERVO] Khởi tạo chân điều khiển...");

  // Giải phóng chân 41, 42 khỏi chức năng JTAG mặc định để tránh xung đột
  gpio_reset_pin((gpio_num_t)PAN_SERVO_PIN);
  gpio_reset_pin((gpio_num_t)TILT_SERVO_PIN);
  delay(50);

  // Cấp phát các bộ hẹn giờ thích hợp (tránh dùng Timer 0 do xung đột với
  // camera)
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  panServo.setPeriodHertz(50); // SG90 chuẩn 50Hz
  tiltServo.setPeriodHertz(50);

  // Đọc phục hồi góc servo từ Preferences (Flash)
  Preferences prefs;
  prefs.begin("servo", true);
  g_servo_state.pan_angle = prefs.getUChar("pan", 90);
  g_servo_state.tilt_angle = prefs.getUChar("tilt", 90);
  prefs.end();

  g_servo_state.last_packet_time =
      0; // Để chế độ bảo vệ tự ngắt điện kích hoạt lúc boot

  Serial.printf("[SERVO] Khởi tạo thành công. Phục hồi góc từ Flash: Pan=%d, "
                "Tilt=%d (Chế độ chờ thả lỏng).\n",
                g_servo_state.pan_angle, g_servo_state.tilt_angle);
}

void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println("============================================");
  Serial.println("  ESP32-S3 Tracker Firmware");
  Serial.println("============================================");
  Serial.printf("  CPU Freq : %d MHz\n", getCpuFrequencyMhz());
  Serial.printf("  Free Heap: %lu bytes\n", esp_get_free_heap_size());
  Serial.println("--------------------------------------------");

  // 1. Setup WiFi
  IPAddress ip;
#if USE_AP_MODE
  Serial.printf("[WiFi] Starting Access Point %s ...\n", AP_SSID);
  WiFi.mode(WIFI_AP);
  bool ap_success = WiFi.softAP(AP_SSID, AP_PASSWORD, AP_CHANNEL);
  if (!ap_success) {
    Serial.println("[WiFi] ERROR: Failed to start Access Point. Halting.");
    while (true)
      delay(1000);
  }
  ip = WiFi.softAPIP();
#else
  Serial.printf("[WiFi] Connecting to %s ...\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  int retry = 0;
  while (WiFi.status() != WL_CONNECTED && retry < 30) {
    delay(500);
    Serial.print(".");
    retry++;
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\n[WiFi] ERROR: Connection failed. Restarting...");
    ESP.restart();
  }
  ip = WiFi.localIP();
#endif

  WiFi.setSleep(false); // Tắt chế độ tiết kiệm năng lượng để tránh trễ socket
                        // và mất gói tin

  Serial.printf("\n[WiFi] WiFi Ready! IP: %s\n", ip.toString().c_str());
  Serial.printf("[WiFi] Stream URL: http://%s/stream\n", ip.toString().c_str());
  Serial.printf("[WiFi] UDP Port  : %s:8888\n", ip.toString().c_str());
  Serial.println("--------------------------------------------");

  // 2. Initialize camera
  if (!initCamera()) {
    Serial.println("[CAM] Camera init failed. Halting.");
    while (true)
      delay(1000);
  }
  Serial.println("[CAM] Camera ready");

  // 3. Initialize servos
  initServos();
  Serial.println("--------------------------------------------");

  // 4. Tạo nhiệm vụ FreeRTOS (Chạy trên nhân 1 để tránh xung đột với hệ thống)
  xTaskCreatePinnedToCore(cameraStreamTask, "CameraStreamTask", 8192, NULL, 5,
                          &xCameraTask, 1);

  xTaskCreatePinnedToCore(udpControlTaskFunc, "UdpControlTask", 4096, NULL, 4,
                          &xUdpTask, 1);

  xTaskCreatePinnedToCore(servoUpdateTask, "ServoUpdateTask", 2048, NULL, 6,
                          &xServoTask, 1);

  Serial.println("[RTOS] All tasks created:");
  Serial.println("  - CameraStreamTask  (Core 1, Priority 5)");
  Serial.println("  - UdpControlTask    (Core 1, Priority 4)");
  Serial.println("  - ServoUpdateTask   (Core 1, Priority 6)");
  Serial.println("============================================");
  Serial.println("  System ready. Waiting for PC client...");
  Serial.println("============================================");
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(5000));
  Serial.printf("[HEARTBEAT] Uptime=%lus  FreeHeap=%lu bytes\n",
                millis() / 1000, esp_get_free_heap_size());
}
