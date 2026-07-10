#pragma once
#include <stdint.h>

// Cấu trúc lưu trữ trạng thái góc của servo dùng chung giữa các task
struct ServoState {
    volatile uint8_t pan_angle;         // 30–150 độ
    volatile uint8_t tilt_angle;        // 40–140 độ
    volatile uint32_t last_packet_time; // Thời gian nhận gói tin UDP cuối cùng (ms)
};

extern ServoState g_servo_state;

void udpControlTaskFunc(void *pvParameters);
