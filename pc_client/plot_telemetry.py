import os
import csv
import sys

def main():
    # Kiem tra thu vien matplotlib
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ERROR] Thu vien 'matplotlib' chua duoc cai dat.")
        print("Vui long chay lenh sau de cai dat: pip install matplotlib")
        sys.exit(1)

    cur_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(cur_dir, "telemetry_log.csv")

    if not os.path.exists(csv_path):
        print(f"[ERROR] Khong tim thay file log du lieu: {csv_path}")
        print("Vui long chay app.py, thuc hien bam duoi (Tracking) de sinh du lieu truoc.")
        sys.exit(1)

    # Đọc dữ liệu từ file CSV
    timestamps = []
    raw_cx = []
    raw_cy = []
    ema_cx = []
    ema_cy = []
    err_x = []
    err_y = []
    pan_rc = []
    tilt_rc = []
    yolo_inf = []
    loop_time = []

    print(f"[PLOT] Dang doc file du lieu: {csv_path}...")
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                timestamps.append(float(row["Timestamp"]))
                raw_cx.append(float(row["Raw_CX"]))
                raw_cy.append(float(row["Raw_CY"]))
                ema_cx.append(float(row["EMA_CX"]))
                ema_cy.append(float(row["EMA_CY"]))
                err_x.append(float(row["Err_X"]))
                err_y.append(float(row["Err_Y"]))
                pan_rc.append(int(row["Pan_RC"]))
                tilt_rc.append(int(row["Tilt_RC"]))
                yolo_inf.append(float(row["YOLO_Inf_Time"]))
                loop_time.append(float(row["Loop_Time"]))
            except Exception as e:
                # Bo qua dong loi neu co
                pass

    if not timestamps:
        print("[ERROR] File du lieu trong. Khong co thong tin de ve do thi.")
        sys.exit(1)

    print(f"[PLOT] Da doc thanh cong {len(timestamps)} diem du lieu.")

    # 1. DO THI 1: SO SANH TOA DO THO VS EMA (Khu nhieu Jitter)
    plt.figure(figsize=(10, 6))
    
    plt.subplot(2, 1, 1)
    plt.plot(timestamps, raw_cx, label="Raw_CX (YOLO thô)", color="#FFC107", alpha=0.6, linestyle="--")
    plt.plot(timestamps, ema_cx, label="EMA_CX (Đã lọc mịn)", color="#00BCD4", linewidth=2)
    plt.title("So sanh Toa do Tam Hop Bao theo truc X (Yaw)")
    plt.ylabel("Toa do X (pixels)")
    plt.grid(True, linestyle=":")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(timestamps, raw_cy, label="Raw_CY (YOLO thô)", color="#FF5722", alpha=0.6, linestyle="--")
    plt.plot(timestamps, ema_cy, label="EMA_CY (Đã lọc mịn)", color="#4CAF50", linewidth=2)
    plt.title("So sanh Toa do Tam Hop Bao theo truc Y (Pitch)")
    plt.xlabel("Thoi gian (giay)")
    plt.ylabel("Toa do Y (pixels)")
    plt.grid(True, linestyle=":")
    plt.legend()

    plt.tight_layout()
    fig1_path = os.path.join(cur_dir, "raw_vs_ema_coordinates.png")
    plt.savefig(fig1_path, dpi=150)
    plt.close()
    print(f"[PLOT] Da sinh do thi 1: {fig1_path}")

    # 2. DO THI 2: XUNG DIEU KHIEN SERVO (RC PWM OUTPUT)
    plt.figure(figsize=(10, 5))
    plt.plot(timestamps, pan_rc, label="Pan PWM (Yaw Speed)", color="#3F51B5", linewidth=1.5)
    plt.plot(timestamps, tilt_rc, label="Tilt PWM (Pitch Speed)", color="#E91E63", linewidth=1.5)
    plt.axhline(y=1500, color="gray", linestyle="-.", label="Neutral (Dung yen - 1500us)")
    plt.title("Xung dieu khien Servo RC PWM theo thoi gian")
    plt.xlabel("Thoi gian (giay)")
    plt.ylabel("Do rong xung (us)")
    plt.ylim(900, 2100)
    plt.grid(True, linestyle=":")
    plt.legend()
    
    fig2_path = os.path.join(cur_dir, "servo_commands.png")
    plt.savefig(fig2_path, dpi=150)
    plt.close()
    print(f"[PLOT] Da sinh do thi 2: {fig2_path}")

    # 3. DO THI 3: DO TRE SUY LUAN & CHU KY VONG LAP (LATENCIES)
    plt.figure(figsize=(10, 5))
    plt.plot(timestamps, loop_time, label="Total Loop Time (Vong lap PyQt6)", color="#9C27B0", linewidth=1.5)
    plt.plot(timestamps, yolo_inf, label="YOLOv11 Inference Time (Suy luan AI)", color="#607D8B", linewidth=1.5)
    plt.title("Do tre phan hoi he thong (Latencies)")
    plt.xlabel("Thoi gian (giay)")
    plt.ylabel("Thoi gian tre (ms)")
    plt.grid(True, linestyle=":")
    plt.legend()

    fig3_path = os.path.join(cur_dir, "latencies.png")
    plt.savefig(fig3_path, dpi=150)
    plt.close()
    print(f"[PLOT] Da sinh do thi 3: {fig3_path}")
    print("[PLOT] Hoan thanh ve tat ca cac do thi chieu chieu chieu!")

if __name__ == "__main__":
    main()
