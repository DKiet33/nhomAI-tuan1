// ============================================================
// udp_control.cpp: Nhận lệnh UDP từ PC để điều khiển Servo
// Lắng nghe cổng UDP 8888 để nhận các lệnh điều hướng từ PC.
// ============================================================
#include "udp_control.h"
#include "Arduino.h"
#include <WiFiUdp.h>
#include <string.h>

#define UDP_PORT 8888
#define UDP_BUF_SIZE 64

ServoState g_servo_state = {
    .pan_angle = 90, .tilt_angle = 90, .last_packet_time = 0};

static WiFiUDP udp;

static float internal_pan = -1.0f;
static float internal_tilt = -1.0f;

void udpControlTaskFunc(void *pvParameters) {
  udp.begin(UDP_PORT);
  Serial.printf("[UDP] Listening on port %d\n", UDP_PORT);

  char buf[UDP_BUF_SIZE];

  while (true) {
    int packetSize = udp.parsePacket();
    if (packetSize > 0) {
      int len = udp.read(buf, UDP_BUF_SIZE - 1);
      if (len > 0) {
        buf[len] = '\0';

        // Trim ký tự khoảng trắng xuống dòng
        while (len > 0 && (buf[len - 1] == '\r' || buf[len - 1] == '\n' ||
                           buf[len - 1] == ' ')) {
          buf[--len] = '\0';
        }

        // Xử lý ghi nhận thời điểm nhận gói tin
        if (strcmp(buf, "TRACKING OFF") == 0) {
          g_servo_state.last_packet_time = 0;
          Serial.println("[UDP-SERVO] Nhận lệnh TRACKING OFF -> Yêu cầu giải "
                         "phóng servo.");
        } else {
          g_servo_state.last_packet_time = millis();
        }

        // Nạp góc từ Flash ở lần chạy đầu tiên
        if (internal_pan < 0.0f) {
          internal_pan = g_servo_state.pan_angle;
        }
        if (internal_tilt < 0.0f) {
          internal_tilt = g_servo_state.tilt_angle;
        }

        // Xử lý dịch góc servo theo hướng lệnh nhận được
        int pan_rc = 1500;
        int tilt_rc = 1500;
        int thrust_rc = 1500;

        if (strncmp(buf, "MOVE ", 5) == 0 &&
            sscanf(buf, "MOVE %d %d %d", &pan_rc, &tilt_rc, &thrust_rc) == 3) {
          // Chuyển đổi lệch RC (-500 đến +500) thành lượng dịch góc tỉ lệ (tối
          // đa 2.5 độ mỗi bước)
          float pan_speed = (pan_rc - 1500) * 0.005f;
          float tilt_speed =
              (tilt_rc - 1500) * 0.005f; // Đổi dấu nếu hướng quay tilt bị ngược

          internal_pan = constrain(internal_pan + pan_speed, 10.0f, 170.0f);
          internal_tilt = constrain(internal_tilt + tilt_speed, 10.0f, 170.0f);

          static uint32_t last_print = 0;
          if (millis() - last_print > 200) {
            Serial.printf("[UDP-SERVO] MOVE -> Pan_RC: %d (Spd: %0.3f), "
                          "Tilt_RC: %d (Spd: %0.3f), Thrust: %d\n",
                          pan_rc, pan_speed, tilt_rc, tilt_speed, thrust_rc);
            last_print = millis();
          }
        }

        // Ghi dữ liệu góc mới vào biến dùng chung cho task điều khiển PWM
        g_servo_state.pan_angle = (uint8_t)internal_pan;
        g_servo_state.tilt_angle = (uint8_t)internal_tilt;
      }
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}
