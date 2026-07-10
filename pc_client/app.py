# ============================================================
# app.py: Giao diện điều khiển bám mục tiêu (Phiên bản PyQt6)
#
# Sử dụng mô hình YOLOv11 để phát hiện khuôn mặt và
# tính toán hướng di chuyển tương đối so với tâm màn hình:
#   - Trái, phải
#   - Lên, xuống
#
# Giao diện được xây dựng bằng thư viện PyQt6.
# ============================================================
import cv2
import os
import time
import socket
import threading
import numpy as np
import yaml
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QFrame, QVBoxLayout, 
                             QHBoxLayout, QGridLayout, QLabel, QPushButton, 
                             QStatusBar)
from PyQt6.QtGui import QImage, QPixmap, QFont, QKeyEvent
from PyQt6.QtCore import QTimer, Qt, QPoint, pyqtSignal

# ------------------------------------------------------------------ #
# Nạp cấu hình từ tệp tin config.yaml tập trung
# ------------------------------------------------------------------ #
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
else:
    print(f"CẢNH BÁO: Không tìm thấy {CONFIG_PATH}, sử dụng cấu hình mặc định.")
    config = {
        "tracking": {
            "deadzone_x": 0.05,
            "deadzone_y": 0.05,
            "p_gain_x": 800.0,
            "p_gain_y": 800.0,
            "p_gain_z": 4500.0,
            "target_area": 0.045,
            "ema_alpha": 0.3
        },
        "recognition": {
            "sface_threshold": 0.363,
            "conf_threshold": 0.5,
            "recognition_interval_frames": 3
        },
        "network": {"udp_port": 8888}
    }

tracking_cfg = config.get("tracking", {})
rec_cfg = config.get("recognition", {})
net_cfg = config.get("network", {})

# Thiết lập mô hình nhận dạng khuôn mặt YuNet & SFace
YUNET_PATH = os.path.join(os.path.dirname(__file__), "yunet.onnx")
SFACE_PATH = os.path.join(os.path.dirname(__file__), "sface.onnx")

def detect_esp32_ip():
    import socket
    try:
        addr_info = socket.getaddrinfo(socket.gethostname(), None)
        ips = [item[4][0] for item in addr_info if not ":" in item[4][0]]
        for ip in ips:
            if ip.startswith("192.168.4."):
                return "192.168.4.1"
    except:
        pass
    return "192.168.1.14"

ESP32_IP   = detect_esp32_ip()
STREAM_URL = f"http://{ESP32_IP}/stream"
UDP_PORT   = net_cfg.get("udp_port", 8888)

# Sử dụng mô hình YOLO11 chuyên biệt nhận dạng khuôn mặt (WIDERFACE)
HF_REPO_ID  = "AdamCodd/YOLOv11n-face-detection"
HF_FILENAME = "model.pt"
CONF_THRES  = rec_cfg.get("conf_threshold", 0.4)   # Ngưỡng nhận diện đối tượng của YOLO
FACE_CLS    = 0                                    # Lớp khuôn mặt trong mô hình này

WINDOW_NAME = "AI Face Tracker | ESP32-S3 Camera"

# Các biến đồng bộ toàn cục cho luồng YOLO chạy ngầm
yolo_detections = []
yolo_inf_ms = 0.0
yolo_lock = threading.Lock()
# ------------------------------------------------------------------ #


class LatestFrameReader:
    """
    Bộ đọc video đa luồng sử dụng kết nối HTTP trực tiếp,
    tránh việc nghẽn hàng đợi và lỗi treo socket.
    """
    def __init__(self, url):
        self.url = url
        self.frame = None
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.last_warn_time = 0.0
        self.stream = None
        
        # Biến trạng thái chẩn đoán
        self.main_thread_last_seen = time.monotonic()
        self.yolo_inf_time = 0.0
        self.total_loop_time = 0.0

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print(f"[READER] Direct HTTP MJPEG reader thread started for {self.url}")

    def _loop(self):
        import urllib.request
        # Vô hiệu hóa proxy hệ thống để tránh trễ kết nối mạng cục bộ trên Windows
        proxy_handler = urllib.request.ProxyHandler({})
        opener = urllib.request.build_opener(proxy_handler)
        urllib.request.install_opener(opener)
        
        bytes_buffer = bytes()
        last_success_time = time.monotonic()
        
        while self.running:
            try:
                stream = self.stream
                if stream is None:
                    # Thiết lập kết nối HTTP trực tiếp
                    self.stream = urllib.request.urlopen(self.url, timeout=5.0)
                    stream = self.stream
                    bytes_buffer = bytes()
                    last_success_time = time.monotonic()
                
                # Đo thời gian đọc dữ liệu từ Socket (Network Latency)
                t_start = time.monotonic()
                data = stream.read(4096)
                read_duration = (time.monotonic() - t_start) * 1000
                
                if not data:
                    raise ConnectionError("Kết nối stream bị ngắt từ máy chủ.")
                
                bytes_buffer += data
                
                # Tìm kiếm điểm bắt đầu của ảnh JPEG
                a = bytes_buffer.find(b'\xff\xd8')
                if a != -1:
                    # Loại bỏ phần dữ liệu thừa trước điểm bắt đầu
                    bytes_buffer = bytes_buffer[a:]
                    
                    # Tìm điểm kết thúc của ảnh JPEG tính từ điểm bắt đầu (chỉ số 0)
                    b = bytes_buffer.find(b'\xff\xd9', 0)
                    if b != -1:
                        jpg = bytes_buffer[0:b+2]
                        bytes_buffer = bytes_buffer[b+2:]
                        
                        # Giải mã ảnh JPEG sang Frame ảnh của OpenCV
                        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        
                        if frame is not None:
                            now = time.monotonic()
                            with self.lock:
                                self.frame = frame
                                self.frame_id += 1
                            
                            # Chẩn đoán độ trễ
                            lag = now - last_success_time
                            if lag > 0.5:
                                print(f"\n[STREAM-RECOVER] Video stream recovered after lag of {lag:.2f} seconds.")
                                print("  [CHẨN ĐOÁN NGUYÊN NHÂN LAG]")
                                diagnosed = False
                                
                                # 1. Do mạng Wifi truyền tải chậm
                                if read_duration > 150:
                                    print(f"    ├─> NGUYÊN NHÂN: Do mạng Wi-Fi chậm hoặc trễ socket. Hàm stream.read() bị nghẽn {read_duration:.0f}ms chờ gói tin.")
                                    print(f"    └─> KHẮC PHỤC: Di chuyển ESP32 gần router hơn, giảm độ phân giải stream trong firmware, hoặc kiểm tra băng thông mạng.")
                                    diagnosed = True
                                
                                # 2. Do CPU của PC xử lý YOLO hoặc giao diện quá tải
                                if self.total_loop_time > 80:
                                    print(f"    ├─> NGUYÊN NHÂN: Do CPU của PC quá tải. Vòng lặp xử lý chính mất {self.total_loop_time:.0f}ms (YOLO: {self.yolo_inf_time:.0f}ms).")
                                    print(f"    └─> KHẮC PHỤC: Sử dụng GPU, giảm độ phân giải YOLO, hoặc tắt bớt ứng dụng chạy ngầm trên PC.")
                                    diagnosed = True
                                
                                # 3. Do luồng giao diện chính bị treo
                                main_gap = now - self.main_thread_last_seen
                                if main_gap > 0.5 and not diagnosed:
                                    print(f"    ├─> NGUYÊN NHÂN: Do luồng giao diện chính bị treo. Không thăm dò frame trong {main_gap:.2f}s.")
                                    print(f"    └─> KHẮC PHỤC: Đảm bảo không chạy tác vụ nghẽn đồng bộ trong luồng chính.")
                                    diagnosed = True
                                    
                                # 4. Do ESP32-CAM bị nghẽn phần cứng
                                if not diagnosed:
                                    print(f"    ├─> NGUYÊN NHÂN: Nghẽn xử lý trên ESP32-CAM. Tốc độ xuất hoặc mã hóa ảnh JPEG bị trễ.")
                                    print(f"    └─> KHẮC PHỤC: Giảm chất lượng ảnh, hạ độ phân giải cấu hình, kiểm tra nguồn cấp 5V ổn định.")
                                last_success_time = now
                
                # Tránh tràn bộ đệm khi dữ liệu lỗi dồn ứ (quá 2MB)
                if len(bytes_buffer) > 2 * 1024 * 1024:
                    bytes_buffer = bytes()
                    
            except Exception as e:
                if not self.running:
                    break
                now = time.monotonic()
                lag = now - last_success_time
                if lag > 0.5 and (now - self.last_warn_time > 2.0):
                    print(f"\n[STREAM-LAG] WARNING: Lỗi kết nối luồng ảnh: {e}. Mất kết nối trong {lag:.2f} giây.")
                    print("  [TRẠNG THÁI HIỆN TẠI]")
                    print("    ├─> CẢNH BÁO: Mất kết nối hoặc Socket hết hạn (Timeout).")
                    print("    └─> DỰ ĐOÁN: Mạng Wifi bị đứt hoặc ESP32-CAM bị treo/khởi động lại.")
                    self.last_warn_time = now
                
                # Đóng kết nối cũ để tạo lại
                if self.stream is not None:
                    try:
                        self.stream.close()
                    except Exception:
                        pass
                    self.stream = None
                time.sleep(0.5)
                
            time.sleep(0.001)

    def read(self):
        with self.lock:
            if self.frame is None:
                return None, -1
            return self.frame.copy(), self.frame_id

    def stop(self):
        self.running = False
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        print("[READER] Reader stopped")


class EMAFilter:
    def __init__(self, alpha_min=0.15, alpha_max=0.70):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.state = None

    def filter(self, box, norm_err):
        # Bình phương sai số chuẩn hóa để tăng tốc phản hồi khi di chuyển nhanh và mượt khi đứng yên
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * (norm_err ** 2)
        alpha = max(self.alpha_min, min(self.alpha_max, alpha))
        
        if self.state is None:
            self.state = np.array(box, dtype=np.float32)
        else:
            self.state = alpha * np.array(box, dtype=np.float32) + (1.0 - alpha) * self.state
        return self.state.tolist(), alpha

    def reset(self):
        self.state = None


class ProportionalTracker:
    """
    Quản lý logic khóa đối tượng và tính toán lệnh điều hướng 3 trục.
    Sử dụng SFace để xác thực danh tính và máy trạng thái để quản lý việc bám đuổi/mất dấu/tự động relock.
    """
    def __init__(self, ip, port, detector=None, recognizer=None):
        self.ip = ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        self.detector = detector
        self.recognizer = recognizer
        
        # Trạng thái máy
        self.tracking_enabled = False
        self.auto_lock_enabled = False
        
        # Các biến trạng thái bám đuổi (IDLE, TRACKING, LOST)
        self.state = "IDLE"  # IDLE, TRACKING, LOST
        self.locked_bbox = None
        self.smoothed_bbox = None
        
        # Đệm lưu trữ mục tiêu đã khóa
        self.cached_embedding = None
        self.cached_face_img = None
        
        # Thông số cấu hình từ config.yaml
        self.deadzone_x = tracking_cfg.get("deadzone_x", 0.05)
        self.deadzone_y = tracking_cfg.get("deadzone_y", 0.05)
        self.p_gain_x = tracking_cfg.get("p_gain_x", 800.0)
        self.p_gain_y = tracking_cfg.get("p_gain_y", 800.0)
        self.p_gain_z = tracking_cfg.get("p_gain_z", 4500.0)
        self.target_area_ref = tracking_cfg.get("target_area", 0.045)
        self.sface_thres = rec_cfg.get("sface_threshold", 0.363)
        self.rec_interval_frames = rec_cfg.get("recognition_interval_frames", 3)
        self.ema_alpha_min = tracking_cfg.get("ema_alpha_min", 0.15)
        self.ema_alpha_max = tracking_cfg.get("ema_alpha_max", 0.70)
        
        # Khởi tạo bộ lọc EMA thích ứng
        self.ema = EMAFilter(alpha_min=self.ema_alpha_min, alpha_max=self.ema_alpha_max)
        
        self.prev_cmd = None
        self.last_send_time = 0.0
        self.current_alpha = self.ema_alpha_min
        self.current_sim = 1.0
        self.candidates_sim = {}
        
        # Biến quản lý ghi dữ liệu Telemetry (CSV)
        self.csv_file = None
        self.csv_writer = None
        self.log_start_time = None

    def send_command(self, cmd):
        """Gửi gói lệnh UDP sang ESP32-S3."""
        if cmd != self.prev_cmd:
            print(f"\n[UDP-DEBUG] Gửi lệnh bám: {cmd}")
            self.prev_cmd = cmd
        try:
            self.sock.sendto(cmd.encode(), (self.ip, self.port))
        except Exception as e:
            print(f"\n[UDP-ERROR] Failed to send packet: {e}")

    def start_logging(self):
        """Khởi tạo file ghi dữ liệu telemetry CSV."""
        try:
            import csv
            cur_dir = os.path.dirname(os.path.abspath(__file__))
            csv_path = os.path.join(cur_dir, "telemetry_log.csv")
            self.csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "Timestamp", "Raw_CX", "Raw_CY", "EMA_CX", "EMA_CY", 
                "Err_X", "Err_Y", "Pan_RC", "Tilt_RC", "YOLO_Inf_Time", "Loop_Time"
            ])
            self.log_start_time = time.monotonic()
            print(f"\n[TELEMETRY] Khoi tao ghi telemetry: {csv_path}")
        except Exception as e:
            print(f"\n[TELEMETRY-ERROR] Khong the mo file ghi log: {e}")
            self.csv_file = None
            self.csv_writer = None

    def stop_logging(self):
        """Đóng file ghi dữ liệu telemetry CSV."""
        if self.csv_file is not None:
            try:
                self.csv_file.close()
                print("\n[TELEMETRY] Da dong file telemetry CSV.")
            except Exception as e:
                print(f"\n[TELEMETRY-ERROR] Loi khi dong file telemetry: {e}")
            self.csv_file = None
            self.csv_writer = None
            self.log_start_time = None

    def log_telemetry(self, raw_cx, raw_cy, ema_cx, ema_cy, err_x, err_y, pan_rc, tilt_rc, yolo_inf, loop_time):
        """Ghi chep thong so vao file CSV."""
        if self.csv_writer is not None and self.log_start_time is not None:
            try:
                ts = time.monotonic() - self.log_start_time
                self.csv_writer.writerow([
                    f"{ts:.3f}", f"{raw_cx:.1f}", f"{raw_cy:.1f}", f"{ema_cx:.1f}", f"{ema_cy:.1f}",
                    f"{err_x:.4f}", f"{err_y:.4f}", f"{pan_rc}", f"{tilt_rc}",
                    f"{yolo_inf:.1f}", f"{loop_time:.1f}"
                ])
            except Exception as e:
                pass

    def update(self, frame, detections, frame_shape, yolo_inf=0.0, loop_time=0.0):
        """Cập nhật thuật toán bám và xuất tín hiệu lệnh di chuyển."""
        fh, fw = frame_shape
        cx_f, cy_f = fw / 2, fh / 2
        
        cmd = "IDLE"
        err_x, err_y, err_z = 0.0, 0.0, 0.0
        pan_rc, tilt_rc, thrust_rc = 1500, 1500, 1500
        
        # 1. Trạng thái IDLE: Chờ khóa qua auto-lock hoặc nhấp chuột
        if self.state == "IDLE":
            self.locked_bbox = None
            self.smoothed_bbox = None
            self.cached_embedding = None
            self.cached_face_img = None
            if self.tracking_enabled:
                self.send_command("TRACKING OFF")
            
            # Tự động khóa đối tượng gần tâm nhất nếu bật auto-lock
            if self.auto_lock_enabled and len(detections) > 0:
                best_bbox = min(detections, key=lambda b: ((b[0]+b[2])/2 - cx_f)**2 + ((b[1]+b[3])/2 - cy_f)**2)
                self.lock_target_by_bbox(frame, best_bbox, fw, fh)
                
        # 2. Trạng thái TRACKING: Đang bám đuổi nhanh
        elif self.state == "TRACKING":
            if len(detections) > 0 and self.locked_bbox is not None:
                old_cx = (self.locked_bbox[0] + self.locked_bbox[2]) / 2
                old_cy = (self.locked_bbox[1] + self.locked_bbox[3]) / 2
                
                best_match = min(detections, key=lambda b: ((b[0]+b[2])/2 - old_cx)**2 + ((b[1]+b[3])/2 - old_cy)**2)
                dist = np.sqrt(((best_match[0]+best_match[2])/2 - old_cx)**2 + ((best_match[1]+best_match[3])/2 - old_cy)**2)
                
                if dist < 120:
                    self.locked_bbox = best_match
                    rx1, ry1, rx2, ry2 = self.locked_bbox
                    
                    # Tính lệch tâm thô
                    raw_cx = (rx1 + rx2) / 2
                    raw_cy = (ry1 + ry2) / 2
                    err_x_raw = (raw_cx - cx_f) / fw
                    err_y_raw = (raw_cy - cy_f) / fh
                    err_dist = np.sqrt(err_x_raw**2 + err_y_raw**2)
                    norm_err = min(1.0, err_dist / 0.5)

                    # Bộ lọc EMA thích ứng
                    smoothed_box, self.current_alpha = self.ema.filter(self.locked_bbox, norm_err)
                    self.smoothed_bbox = smoothed_box
                    sx1, sy1, sx2, sy2 = smoothed_box
                    
                    target_cx = (sx1 + sx2) / 2
                    target_cy = (sy1 + sy2) / 2
                    
                    # Tính toán similarity cho khuôn mặt đang bám (Chạy định kỳ dựa trên số frame cấu hình trong yaml)
                    if not hasattr(self, 'sim_frame_counter'):
                        self.sim_frame_counter = 0
                    self.sim_frame_counter += 1
                    
                    if self.sim_frame_counter % self.rec_interval_frames == 0:
                        if self.detector is not None and self.recognizer is not None and self.cached_embedding is not None:
                            try:
                                rx1, ry1, rx2, ry2 = [int(v) for v in best_match]
                                rx1, ry1 = max(0, rx1), max(0, ry1)
                                rx2, ry2 = min(fw, rx2), min(fh, ry2)
                                if rx2 > rx1 and ry2 > ry1:
                                    face_roi = frame[ry1:ry2, rx1:rx2]
                                    h_roi, w_roi = face_roi.shape[:2]
                                    
                                    # Định vị khuôn mặt trên lát cắt nhỏ (ROI) thay vì chạy trên toàn bộ ảnh gốc lớn
                                    self.detector.setInputSize((w_roi, h_roi))
                                    _, faces_yn = self.detector.detect(face_roi)
                                    
                                    if faces_yn is not None and len(faces_yn) > 0:
                                        # Có landmarks trong ROI -> alignCrop và trích xuất embedding
                                        aligned = self.recognizer.alignCrop(face_roi, faces_yn[0])
                                        feat = self.recognizer.feature(aligned)
                                        self.current_sim = self.recognizer.match(self.cached_embedding, feat, cv2.FaceRecognizerSF_FR_COSINE)
                                    else:
                                        # Fallback: Resize trực tiếp ảnh crop YOLO về 112x112 không cần căn chỉnh
                                        resized_face = cv2.resize(face_roi, (112, 112))
                                        feat = self.recognizer.feature(resized_face)
                                        self.current_sim = self.recognizer.match(self.cached_embedding, feat, cv2.FaceRecognizerSF_FR_COSINE)
                                    
                                    # Chủ động chuyển sang LOST nếu bám nhầm người (điểm tương đồng dưới ngưỡng)
                                    if self.current_sim < self.sface_thres:
                                        self.state = "LOST"
                                        self.ema.reset()
                                        print(f"\n[LOST-IDENTITY] Điểm tương đồng giảm dưới ngưỡng ({self.current_sim:.3f} < {self.sface_thres}). Chuyển trạng thái: LOST.")
                            except Exception as e:
                                pass
                    
                    # Tính toán sai số lệch tâm chuẩn hóa [-0.5, 0.5]
                    err_x = (target_cx - cx_f) / fw
                    err_y = (target_cy - cy_f) / fh
                    
                    # Tính toán sai số khoảng cách Tiến/Lùi Z-axis dựa trên diện tích
                    box_w = sx2 - sx1
                    box_h = sy2 - sy1
                    area_ratio = (box_w * box_h) / (fw * fh)
                    err_z = self.target_area_ref - area_ratio
                    
                    # Điều khiển tỉ lệ P
                    if abs(err_x) > self.deadzone_x:
                        pan_rc = int(1500 + err_x * self.p_gain_x)
                    if abs(err_y) > self.deadzone_y:
                        tilt_rc = int(1500 + err_y * self.p_gain_y)
                    
                    thrust_rc = int(1500 + err_z * self.p_gain_z)
                    
                    pan_rc = max(1000, min(2000, pan_rc))
                    tilt_rc = max(1000, min(2000, tilt_rc))
                    thrust_rc = max(1000, min(2000, thrust_rc))
                    
                    cmd = f"MOVE {pan_rc} {tilt_rc} {thrust_rc}"
                    
                    # Gửi lệnh điều khiển UDP định kỳ ~25Hz
                    if self.tracking_enabled:
                        now = time.monotonic()
                        if now - self.last_send_time >= 0.04:
                            self.send_command(cmd)
                            self.last_send_time = now
                            # Ghi nhận dữ liệu telemetry CSV
                            rx1, ry1, rx2, ry2 = self.locked_bbox
                            raw_cx = (rx1 + rx2) / 2
                            raw_cy = (ry1 + ry2) / 2
                            self.log_telemetry(raw_cx, raw_cy, target_cx, target_cy, err_x, err_y, pan_rc, tilt_rc, yolo_inf, loop_time)
                else:
                    # Mất dấu do di chuyển quá xa
                    self.state = "LOST"
                    self.ema.reset()
                    print(f"\n[LOST-TRACKING] Di chuyển vượt ngưỡng ({dist:.0f}px > 120px). Chuyển trạng thái: LOST.")
            else:
                # Mất dấu hoàn toàn
                self.state = "LOST"
                self.ema.reset()
                print(f"\n[LOST-TRACKING] Không phát hiện khuôn mặt nào. Chuyển trạng thái: LOST.")

        # 3. Trạng thái LOST: Quét nhận diện SFace để tự động relock (Không fallback đơn mục tiêu)
        elif self.state == "LOST":
            if self.tracking_enabled:
                self.send_command("TRACKING OFF")
            
            # Cập nhật cache quét similarity định kỳ dựa trên số frame cấu hình
            if not hasattr(self, 'lost_frame_counter'):
                self.lost_frame_counter = 0
            self.lost_frame_counter += 1
            
            if self.lost_frame_counter % self.rec_interval_frames == 0:
                self.candidates_sim = {}
                best_sim = -1.0
                best_face_bbox = None
                
                if self.detector is not None and self.recognizer is not None and self.cached_embedding is not None:
                    for idx, b in enumerate(detections):
                        try:
                            rx1, ry1, rx2, ry2 = [int(v) for v in b]
                            rx1, ry1 = max(0, rx1), max(0, ry1)
                            rx2, ry2 = min(fw, rx2), min(fh, ry2)
                            if rx2 > rx1 and ry2 > ry1:
                                face_roi = frame[ry1:ry2, rx1:rx2]
                                h_roi, w_roi = face_roi.shape[:2]
                                
                                # Chạy YuNet trên diện tích nhỏ (ROI)
                                self.detector.setInputSize((w_roi, h_roi))
                                _, faces_yn = self.detector.detect(face_roi)
                                
                                sim = -1.0
                                if faces_yn is not None and len(faces_yn) > 0:
                                    aligned = self.recognizer.alignCrop(face_roi, faces_yn[0])
                                    feat = self.recognizer.feature(aligned)
                                    sim = self.recognizer.match(self.cached_embedding, feat, cv2.FaceRecognizerSF_FR_COSINE)
                                else:
                                    # Fallback
                                    resized_face = cv2.resize(face_roi, (112, 112))
                                    feat = self.recognizer.feature(resized_face)
                                    sim = self.recognizer.match(self.cached_embedding, feat, cv2.FaceRecognizerSF_FR_COSINE)
                                
                                self.candidates_sim[idx] = sim
                                if sim > best_sim:
                                    best_sim = sim
                                    best_face_bbox = b
                        except:
                            pass
                
                    # Thực hiện khóa lại nếu danh tính trùng khớp vượt ngưỡng
                    if best_sim >= self.sface_thres and best_face_bbox is not None:
                        self.locked_bbox = best_face_bbox
                        self.state = "TRACKING"
                        self.ema.reset()
                        self.candidates_sim = {}
                        print(f"\n[AUTO-RELOCK] Tìm thấy khuôn mặt cũ! Sim: {best_sim:.3f} >= {self.sface_thres}. Tự động KHÓA LẠI!")
        
        return {
            "state": self.state,
            "cmd": cmd,
            "err_x": err_x * fw,
            "err_y": err_y * fh,
            "pan_rc": pan_rc,
            "tilt_rc": tilt_rc,
            "thrust_rc": thrust_rc
        }

    def lock_target_by_bbox(self, frame, yolo_bbox, fw, fh):
        """Khóa khuôn mặt được chỉ định bằng SFace và chuyển trạng thái sang TRACKING."""
        self.cached_embedding = None
        self.cached_face_img = None
        
        if self.detector is None or self.recognizer is None:
            # Fallback không có mô hình nhận diện SFace
            self.locked_bbox = yolo_bbox
            self.state = "TRACKING"
            self.ema.reset()
            return

        self.locked_bbox = yolo_bbox
        
        # Chạy nhận diện YuNet để lấy đặc trưng
        self.detector.setInputSize((fw, fh))
        _, faces_yn = self.detector.detect(frame)
        if faces_yn is not None:
            # So khớp box YuNet gần YOLO nhất bằng khoảng cách 2D
            best_yn_idx = -1
            min_dist_yn = 99999.0
            yolo_cx = (yolo_bbox[0] + yolo_bbox[2]) / 2
            yolo_cy = (yolo_bbox[1] + yolo_bbox[3]) / 2
            
            for idx, face in enumerate(faces_yn):
                bbox = face[0:4].astype(int)
                yn_cx = bbox[0] + bbox[2] / 2
                yn_cy = bbox[1] + bbox[3] / 2
                dist_yn = (yn_cx - yolo_cx)**2 + (yn_cy - yolo_cy)**2
                if dist_yn < min_dist_yn:
                    min_dist_yn = dist_yn
                    best_yn_idx = idx
            
            if best_yn_idx != -1:
                try:
                    aligned = self.recognizer.alignCrop(frame, faces_yn[best_yn_idx])
                    self.cached_embedding = self.recognizer.feature(aligned).copy()
                    
                    # Lưu ảnh crop mẫu khuôn mặt góc nhìn chuẩn
                    x1, y1, x2, y2 = yolo_bbox
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    x, y = max(0, x1), max(0, y1)
                    w, h = min(fw - x, x2 - x1), min(fh - y, y2 - y1)
                    self.cached_face_img = frame[y:y+h, x:x+w].copy()
                    
                    self.state = "TRACKING"
                    self.ema.reset()
                    print(f"\n[LOCK] Khóa mục tiêu thành công! Chuyển sang trạng thái: TRACKING.")
                except Exception as e:
                    print(f"[LOCK-ERROR] Không thể căn chỉnh và trích xuất embedding SFace: {e}")
                    # Nếu lỗi, fallback bám hình học đơn thuần không SFace
                    self.state = "TRACKING"
                    self.ema.reset()
        else:
            # Fallback bám YOLO
            self.state = "TRACKING"
            self.ema.reset()


def draw_decorations(frame, detections, tracker):
    """Vẽ các ký hiệu định vị lên ảnh."""
    fh, fw = frame.shape[:2]
    cx_frame = fw // 2
    cy_frame = fh // 2

    # 1. Vẽ hồng tâm và chữ thập
    cv2.line(frame, (cx_frame - 20, cy_frame), (cx_frame + 20, cy_frame), (0, 255, 255), 2)
    cv2.line(frame, (cx_frame, cy_frame - 20), (cx_frame, cy_frame + 20), (0, 255, 255), 2)
    cv2.circle(frame, (cx_frame, cy_frame), 40, (0, 255, 255), 1)

    # 2. Vẽ vùng chết
    dz_x = int(fw * tracker.deadzone_x)
    dz_y = int(fh * tracker.deadzone_y)
    cv2.rectangle(frame, (cx_frame - dz_x, cy_frame - dz_y), (cx_frame + dz_x, cy_frame + dz_y), (0, 180, 180), 1)

    # 3. Vẽ các khung nhận diện tùy theo trạng thái của tracker
    if tracker.state == "TRACKING":
        # Vẽ hộp thô màu đỏ
        if tracker.locked_bbox is not None:
            rx1, ry1, rx2, ry2 = [int(v) for v in tracker.locked_bbox]
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 1)
        # Vẽ hộp mịn màu xanh lá
        if tracker.smoothed_bbox is not None:
            sx1, sy1, sx2, sy2 = [int(v) for v in tracker.smoothed_bbox]
            cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 0), 3)
            
            # Vẽ độ tương đồng Sim lên hộp
            cv2.putText(frame, f"Sim: {tracker.current_sim:.2f}", (sx1, sy1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Vẽ tâm mục tiêu bám
            tcx = int((sx1 + sx2) / 2)
            tcy = int((sy1 + sy2) / 2)
            cv2.circle(frame, (tcx, tcy), 5, (0, 255, 0), -1)
            cv2.line(frame, (cx_frame, cy_frame), (tcx, tcy), (0, 255, 255), 2)
        
        # Vẽ các khuôn mặt khác có trong khung hình (màu xám nhạt)
        for b in detections:
            if tracker.locked_bbox is None or not (abs(b[0] - tracker.locked_bbox[0]) < 10 and abs(b[1] - tracker.locked_bbox[1]) < 10):
                cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (200, 200, 200), 1)
                
    elif tracker.state == "LOST":
        # Trong trạng thái LOST, vẽ các khung màu cam từ YOLO kèm theo điểm tương đồng SFace được lưu trong cache
        for idx, b in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2) # Màu cam nhạt
            
            # Hiển thị điểm tương đồng nếu đã được tính toán và lưu trong cache
            sim = tracker.candidates_sim.get(idx, None)
            if sim is not None:
                cv2.putText(frame, f"Sim: {sim:.2f}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                
    else: # IDLE
        for b in detections:
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)

    # 4. Hiển thị ảnh cache mục tiêu ở góc trên bên phải (PIP)
    if tracker.cached_face_img is not None:
        try:
            pip_img = cv2.resize(tracker.cached_face_img, (100, 100))
            frame[10:110, fw-110:fw-10] = pip_img
            cv2.rectangle(frame, (fw-110, 10), (fw-10, 110), (255, 255, 255), 2)
            cv2.putText(frame, f"Locked", (fw-110, 125), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        except:
            pass

    return frame


class ClickableLabel(QLabel):
    """
    Nhãn QLabel tùy biến hỗ trợ phát tín hiệu khi nhấp chuột trái.
    """
    clicked = pyqtSignal(QPoint)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(event.position().toPoint())


class MainWindow(QMainWindow):
    """
    Cửa sổ chính của giao diện điều khiển PyQt6.
    """
    def __init__(self, model, tracker, reader, cmd_vietnamese):
        super().__init__()
        self.model = model
        self.tracker = tracker
        self.reader = reader
        self.cmd_vietnamese = cmd_vietnamese
        
        # Biến đếm hiệu năng
        self.last_rendered_fid = -1
        self.fps = 0.0
        self.fps_counter = 0
        self.fps_timer = time.monotonic()
        
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("AI Face Tracker | ESP32-S3 Camera")
        self.setStyleSheet("""
            QMainWindow {
                background-color: #121212;
            }
            QWidget {
                color: #E0E0E0;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QFrame#panelFrame {
                background-color: #1E1E1E;
                border: 1px solid #2D2D2D;
                border-radius: 12px;
            }
            QLabel {
                font-weight: bold;
            }
        """)
        
        # Central Widget & Main Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 10, 15, 5)
        main_layout.setSpacing(10)
        
        # Khung Video
        self.video_frame = QWidget()
        self.video_frame.setObjectName("videoFrame")
        self.video_frame.setStyleSheet("""
            QWidget#videoFrame {
                background-color: #000000;
                border: 1px solid #333333;
                border-radius: 12px;
            }
        """)
        video_layout = QVBoxLayout(self.video_frame)
        video_layout.setContentsMargins(2, 2, 2, 2)
        
        self.video_label = ClickableLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: #000000; border-radius: 10px;")
        self.video_label.clicked.connect(self.on_video_click)
        video_layout.addWidget(self.video_label)
        
        main_layout.addWidget(self.video_frame, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # Bảng điều khiển phân chia thành 2 dòng panel riêng biệt sắp xếp đứng
        panels_container = QWidget()
        panels_layout = QVBoxLayout(panels_container)
        panels_layout.setContentsMargins(0, 5, 0, 5)
        panels_layout.setSpacing(10)
        
        # Dòng 1: Gồm Panel Nút bấm (Trái) và Panel Thông số (Phải)
        row1_widget = QWidget()
        row1_layout = QHBoxLayout(row1_widget)
        row1_layout.setContentsMargins(0, 0, 0, 0)
        row1_layout.setSpacing(15)
        
        # --- Panel 1: Điều khiển (Buttons Card) ---
        self.panel_buttons = QFrame()
        self.panel_buttons.setObjectName("panelButtons")
        self.panel_buttons.setStyleSheet("""
            QFrame#panelButtons {
                background-color: #1E1E1E;
                border: 1px solid #2D2D2D;
                border-radius: 16px;
            }
        """)
        buttons_layout = QVBoxLayout(self.panel_buttons)
        buttons_layout.setContentsMargins(15, 12, 15, 12)
        buttons_layout.setSpacing(8)
        
        # Nút bấm Auto Lock trạng thái
        self.btn_autolock = QPushButton("Tự động khóa đối tượng gần tâm nhất: TẮT (A)")
        self.btn_autolock.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        self.btn_autolock.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_autolock.clicked.connect(self.toggle_autolock)
        self.update_autolock_button_ui()
        buttons_layout.addWidget(self.btn_autolock)
        
        # Nút bấm Hủy khóa
        self.btn_unlock = QPushButton("Hủy khóa (R)")
        self.btn_unlock.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.btn_unlock.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_unlock.clicked.connect(self.reset_lock)
        self.btn_unlock.setStyleSheet("""
            QPushButton {
                background-color: #D32F2F;
                color: white;
                border-radius: 6px;
                font-weight: bold;
                height: 28px;
                border: none;
            }
            QPushButton:hover {
                background-color: #C62828;
            }
        """)
        buttons_layout.addWidget(self.btn_unlock)
        
        row1_layout.addWidget(self.panel_buttons, stretch=1)
        
        # --- Panel 2: Thông tin hệ thống (Info Card) ---
        self.panel_info = QFrame()
        self.panel_info.setObjectName("panelInfo")
        self.panel_info.setStyleSheet("""
            QFrame#panelInfo {
                background-color: #1E1E1E;
                border: 1px solid #2D2D2D;
                border-radius: 16px;
            }
        """)
        info_layout = QGridLayout(self.panel_info)
        info_layout.setContentsMargins(15, 12, 15, 12)
        info_layout.setHorizontalSpacing(10)
        info_layout.setVerticalSpacing(6)
        
        # 1. Kết nối UDP
        lbl_stream_title = QLabel("Kết nối UDP:")
        lbl_stream_title.setStyleSheet("color: #888888; font-size: 11px; border: none; background: transparent;")
        self.lbl_stream = QLabel("TẮT")
        self.lbl_stream.setStyleSheet("color: #888888; font-weight: bold; font-size: 11px; border: none; background: transparent;")
        info_layout.addWidget(lbl_stream_title, 0, 0, Qt.AlignmentFlag.AlignLeft)
        info_layout.addWidget(self.lbl_stream, 0, 1, Qt.AlignmentFlag.AlignRight)
        
        # 2. Trạng thái mục tiêu
        lbl_state_title = QLabel("Trạng thái:")
        lbl_state_title.setStyleSheet("color: #888888; font-size: 11px; border: none; background: transparent;")
        self.lbl_state = QLabel("CHỜ KHÓA")
        self.lbl_state.setStyleSheet("color: #888888; font-weight: bold; font-size: 11px; border: none; background: transparent;")
        info_layout.addWidget(lbl_state_title, 1, 0, Qt.AlignmentFlag.AlignLeft)
        info_layout.addWidget(self.lbl_state, 1, 1, Qt.AlignmentFlag.AlignRight)
        
        # 3. Lệch tâm X/Y
        lbl_coords_title = QLabel("Lệch tâm:")
        lbl_coords_title.setStyleSheet("color: #888888; font-size: 11px; border: none; background: transparent;")
        self.lbl_coords = QLabel("X=+00px Y=+00px")
        self.lbl_coords.setStyleSheet("color: #CCCCCC; font-family: 'Courier New'; font-weight: bold; font-size: 11px; border: none; background: transparent;")
        info_layout.addWidget(lbl_coords_title, 2, 0, Qt.AlignmentFlag.AlignLeft)
        info_layout.addWidget(self.lbl_coords, 2, 1, Qt.AlignmentFlag.AlignRight)

        # 4. Hệ số lọc EMA Alpha
        lbl_alpha_title = QLabel("EMA Alpha:")
        lbl_alpha_title.setStyleSheet("color: #888888; font-size: 11px; border: none; background: transparent;")
        self.lbl_alpha = QLabel("0.30")
        self.lbl_alpha.setStyleSheet("color: #00BCD4; font-family: 'Courier New'; font-weight: bold; font-size: 11px; border: none; background: transparent;")
        info_layout.addWidget(lbl_alpha_title, 3, 0, Qt.AlignmentFlag.AlignLeft)
        info_layout.addWidget(self.lbl_alpha, 3, 1, Qt.AlignmentFlag.AlignRight)
        
        # 5. Hiệu năng hệ thống
        lbl_perf_title = QLabel("Hiệu năng:")
        lbl_perf_title.setStyleSheet("color: #888888; font-size: 11px; border: none; background: transparent;")
        self.lbl_perf = QLabel("0.0 FPS | 0ms")
        self.lbl_perf.setStyleSheet("color: #CCCCCC; font-family: 'Courier New'; font-weight: bold; font-size: 11px; border: none; background: transparent;")
        info_layout.addWidget(lbl_perf_title, 4, 0, Qt.AlignmentFlag.AlignLeft)
        info_layout.addWidget(self.lbl_perf, 4, 1, Qt.AlignmentFlag.AlignRight)
        
        row1_layout.addWidget(self.panel_info, stretch=1)
        panels_layout.addWidget(row1_widget)
        
        # Dòng 2: Gồm Panel Lệnh thực thi (Trải rộng phía dưới)
        # --- Panel 3: Lệnh thực thi (Command Card) ---
        self.panel_cmd = QFrame()
        self.panel_cmd.setObjectName("panelCmd")
        self.panel_cmd.setStyleSheet("""
            QFrame#panelCmd {
                background-color: #1E1E1E;
                border: 1px solid #2D2D2D;
                border-radius: 16px;
            }
        """)
        cmd_layout = QVBoxLayout(self.panel_cmd)
        cmd_layout.setContentsMargins(15, 12, 15, 12)
        
        self.lbl_cmd = QLabel("LỆNH: TẮT BÁM ĐUỔI")
        self.lbl_cmd.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self.lbl_cmd.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cmd.setStyleSheet("color: #888888; border: none; background: transparent;")
        self.lbl_cmd.setWordWrap(False)
        cmd_layout.addWidget(self.lbl_cmd)
        
        panels_layout.addWidget(self.panel_cmd)
        
        main_layout.addWidget(panels_container)
        
        # Thanh trạng thái dưới cùng (Footer Shortcuts)
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.setStyleSheet("""
            QStatusBar {
                background-color: #0F0F0F;
                color: #777777;
                font-size: 11px;
                border-top: 1px solid #1E1E1E;
            }
        """)
        self.status_bar.showMessage("Phím tắt:  [T] Bật/Tắt UDP  |  [A] Tự động khóa  |  [L] Khóa tâm  |  [R] Hủy khóa  |  [Q / ESC] Thoát")
        
        # Kích thước cố định của cửa sổ
        win_w, win_h = 780, 730
        self.setFixedSize(win_w, win_h)
        
        # Căn giữa cửa sổ chính trên màn hình
        screen = QApplication.primaryScreen().geometry()
        pos_x = (screen.width() - win_w) // 2
        pos_y = (screen.height() - win_h) // 2
        self.move(pos_x, pos_y)
        
        # Bộ lập lịch cập nhật GUI
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_gui)
        self.timer.start(10)

    def toggle_tracking(self):
        self.tracker.tracking_enabled = not self.tracker.tracking_enabled
        print(f"\n[APP] Tracking toggled to: {self.tracker.tracking_enabled}")
        if self.tracker.tracking_enabled:
            self.tracker.start_logging()
        else:
            self.tracker.stop_logging()
            # Gửi liên tiếp 5 gói tin để giải phóng servo lập tức qua mạng không tin cậy
            for _ in range(5):
                self.tracker.send_command("TRACKING OFF")
                time.sleep(0.01)

    def toggle_autolock(self):
        self.tracker.auto_lock_enabled = not self.tracker.auto_lock_enabled
        self.update_autolock_button_ui()
        print(f"\n[APP] Auto lock toggled to: {self.tracker.auto_lock_enabled}")

    def update_autolock_button_ui(self):
        if self.tracker.auto_lock_enabled:
            self.btn_autolock.setText("Tự động khóa đối tượng gần tâm nhất: BẬT (A)")
            self.btn_autolock.setStyleSheet("""
                QPushButton {
                    background-color: #2E7D32;
                    color: white;
                    border-radius: 6px;
                    font-weight: bold;
                    height: 24px;
                    padding-left: 10px;
                    padding-right: 10px;
                    border: none;
                }
                QPushButton:hover {
                    background-color: #1B5E20;
                }
            """)
        else:
            self.btn_autolock.setText("Tự động khóa đối tượng gần tâm nhất: TẮT (A)")
            self.btn_autolock.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #CCCCCC;
                    border-radius: 6px;
                    font-weight: bold;
                    height: 24px;
                    padding-left: 10px;
                    padding-right: 10px;
                    border: none;
                }
                QPushButton:hover {
                    background-color: #616161;
                }
            """)

    def lock_target(self):
        frame_now, _ = self.reader.read()
        if frame_now is not None:
            fh, fw = frame_now.shape[:2]
            results_now = self.model(frame_now, verbose=False)
            detections_now = []
            for r in results_now:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    if conf >= CONF_THRES and cls_id == FACE_CLS:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        detections_now.append((x1, y1, x2, y2))
            if detections_now:
                cx_f = fw / 2
                cy_f = fh / 2
                best_bbox = min(detections_now, key=lambda b: ((b[0]+b[2])/2 - cx_f)**2 + ((b[1]+b[3])/2 - cy_f)**2)
                self.tracker.lock_target_by_bbox(frame_now, best_bbox, fw, fh)
                print(f"\n[APP] Locked onto target closest to center")
            else:
                print("[APP] No target detected to lock")

    def reset_lock(self):
        self.tracker.state = "IDLE"
        self.tracker.locked_bbox = None
        self.tracker.smoothed_bbox = None
        self.tracker.cached_embedding = None
        self.tracker.cached_face_img = None
        self.tracker.candidates_sim = {}
        
        # Nếu đang bật chế độ auto-lock, tắt nó đi và cập nhật lại giao diện nút bấm
        if self.tracker.auto_lock_enabled:
            self.tracker.auto_lock_enabled = False
            self.update_autolock_button_ui()
            print("[APP] Auto-lock disabled via lock release")
            
        self.tracker.stop_logging()
        for _ in range(5):
            self.tracker.send_command("TRACKING OFF")
            time.sleep(0.01)
        print("\n[APP] Target lock released & servo unlocked")

    def quit_app(self):
        print("\n[APP] Destructor called. Stopping tasks and exiting process...")
        self.tracker.stop_logging()
        for _ in range(5):
            self.tracker.send_command("TRACKING OFF")
            time.sleep(0.01)
        self.reader.stop()
        QApplication.quit()
        os._exit(0)

    def closeEvent(self, event):
        self.quit_app()

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        if key == Qt.Key.Key_T:
            self.toggle_tracking()
        elif key == Qt.Key.Key_A:
            self.toggle_autolock()
        elif key == Qt.Key.Key_L:
            self.lock_target()
        elif key == Qt.Key.Key_R:
            self.reset_lock()
        elif key == Qt.Key.Key_BracketLeft:
            self.tracker.target_area_ref = max(0.01, self.tracker.target_area_ref - 0.005)
            print(f"\n[CONFIG] Giảm Target Area mục tiêu: {self.tracker.target_area_ref:.3f}")
        elif key == Qt.Key.Key_BracketRight:
            self.tracker.target_area_ref = min(0.30, self.tracker.target_area_ref + 0.005)
            print(f"\n[CONFIG] Tăng Target Area mục tiêu: {self.tracker.target_area_ref:.3f}")
        elif key == Qt.Key.Key_Q or key == Qt.Key.Key_Escape:
            self.quit_app()
        else:
            super().keyPressEvent(event)

    def on_video_click(self, pos):
        frame_now, _ = self.reader.read()
        if frame_now is None:
            return
        fh, fw = frame_now.shape[:2]
        
        # Nhãn video hiển thị ở kích thước cố định 640x480
        click_x = pos.x() * (fw / 640.0)
        click_y = pos.y() * (fh / 480.0)
        
        global yolo_detections
        with yolo_lock:
            current_dets = list(yolo_detections)
            
        candidates = []
        for bbox in current_dets:
            x1, y1, x2, y2 = bbox
            if x1 <= click_x <= x2 and y1 <= click_y <= y2:
                candidates.append(bbox)
                
        if candidates:
            best_bbox = min(candidates, key=lambda b: ((b[0]+b[2])/2 - click_x)**2 + ((b[1]+b[3])/2 - click_y)**2)
            self.tracker.lock_target_by_bbox(frame_now, best_bbox, fw, fh)
            print(f"\n[APP] Clicked: locked target at center ({ (best_bbox[0]+best_bbox[2])/2:.0f}, { (best_bbox[1]+best_bbox[3])/2:.0f})")
        else:
            self.reset_lock()

    def update_gui(self):
        global yolo_detections, yolo_inf_ms
        
        loop_start = time.monotonic()
        self.reader.main_thread_last_seen = loop_start
        
        frame, fid = self.reader.read()
        if frame is not None and fid > self.last_rendered_fid:
            self.last_rendered_fid = fid
            fh, fw = frame.shape[:2]
            
            with yolo_lock:
                detections = list(yolo_detections)
                inf_ms = yolo_inf_ms
                
            loop_time = getattr(self, 'last_loop_duration', 0.0)
            debug_info = self.tracker.update(frame, detections, (fh, fw), inf_ms, loop_time)
            
            self.fps_counter += 1
            elapsed = time.monotonic() - self.fps_timer
            if elapsed >= 1.0:
                self.fps = self.fps_counter / elapsed
                self.fps_counter = 0
                self.fps_timer = time.monotonic()
                
            state = debug_info.get("state", "IDLE")
            cmd = debug_info.get("cmd", "IDLE")
            err_x = debug_info.get("err_x", 0)
            err_y = debug_info.get("err_y", 0)
            tracking_enabled = self.tracker.tracking_enabled
            
            # Cập nhật hiển thị lệnh và màu sắc tương ứng
            if state == "TRACKING":
                cmd_display = cmd
                cmd_color = "#4CAF50" # Xanh lá
            elif state == "LOST":
                cmd_display = "MẤT DẤU - ĐANG QUÉT TÌM..."
                cmd_color = "#FF9800" # Cam
            else:
                cmd_display = "CHỜ KHÓA MỤC TIÊU"
                cmd_color = "#888888" # Xám
                
            # Print telemetry to console
            print(f"\r[TELEMETRY] UDP Stream: {'ON' if tracking_enabled else 'OFF':3s} | State: {state:8s} | Alpha: {self.tracker.current_alpha:.2f} | LỆNH: {cmd:25s} | Err: X={err_x:+4.0f}px Y={err_y:+4.0f}px | FPS: {self.fps:4.1f} | INF: {inf_ms:3.0f}ms", end="", flush=True)
            
            # Cập nhật hiển thị giao diện
            # Cập nhật hiển thị giao diện kết quả chuẩn hóa
            # 1. Trạng thái kết nối UDP
            if tracking_enabled:
                self.lbl_stream.setText("BẬT")
                self.lbl_stream.setStyleSheet("color: #4CAF50; font-weight: bold; font-size: 11px; border: none; background: transparent;")
            else:
                self.lbl_stream.setText("TẮT")
                self.lbl_stream.setStyleSheet("color: #888888; font-weight: bold; font-size: 11px; border: none; background: transparent;")
                
            # 2. Trạng thái mục tiêu
            if state == "TRACKING":
                self.lbl_state.setText("ĐÃ KHÓA")
                self.lbl_state.setStyleSheet("color: #4CAF50; font-weight: bold; font-size: 11px; border: none; background: transparent;")
            elif state == "LOST":
                self.lbl_state.setText("MẤT DẤU")
                self.lbl_state.setStyleSheet("color: #FF9800; font-weight: bold; font-size: 11px; border: none; background: transparent;")
            else:
                self.lbl_state.setText("CHỜ KHÓA")
                self.lbl_state.setStyleSheet("color: #888888; font-weight: bold; font-size: 11px; border: none; background: transparent;")
                
            # 3. Lệnh điều hướng
            self.lbl_cmd.setText(f"LỆNH: {cmd_display}")
            self.lbl_cmd.setStyleSheet(f"color: {cmd_color};")
            
            # 4. Các thông số chẩn đoán thời gian thực
            self.lbl_coords.setText(f"X={err_x:+.0f}px Y={err_y:+.0f}px")
            self.lbl_alpha.setText(f"{self.tracker.current_alpha:.2f}")
            self.lbl_perf.setText(f"{self.fps:.1f} FPS | {inf_ms:.0f}ms")
            
            # 5. Vẽ luồng ảnh và hiển thị lên QLabel
            annotated_frame = draw_decorations(frame, detections, self.tracker)
            resized_frame = cv2.resize(annotated_frame, (640, 480))
            rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.video_label.setPixmap(pixmap)
            
            loop_duration = (time.monotonic() - loop_start) * 1000
            self.last_loop_duration = loop_duration
            self.reader.yolo_inf_time = inf_ms
            self.reader.total_loop_time = loop_duration


def main():
    import sys
    print("============================================")
    print("  AI Face Tracker System — PC Client (PyQt6)")
    print("============================================")
    print(f"  Target IP  : {ESP32_IP}")
    print(f"  Stream URL : {STREAM_URL}")
    print(f"  UDP Port   : {UDP_PORT}")
    print("--------------------------------------------")

    # Kiểm tra xem có tệp mô hình cục bộ không để tránh tải xuống từ internet
    local_model_path = os.path.join(os.path.dirname(__file__), "model.pt")
    if os.path.exists("model.pt"):
        model_path = "model.pt"
        print(f"[YOLO] Phát hiện mô hình cục bộ tại thư mục làm việc: {model_path}")
    elif os.path.exists(local_model_path):
        model_path = local_model_path
        print(f"[YOLO] Phát hiện mô hình cục bộ tại thư mục mã nguồn: {model_path}")
    else:
        print("[YOLO] Không tìm thấy mô hình cục bộ. Bắt đầu tải từ Hugging Face...")
        model_path = None
        for attempt in range(1, 26):
            try:
                model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
                break
            except Exception as e:
                print(f"CẢNH BÁO: Tải mô hình thất bại, đang thử lại {attempt}/25...")
                if attempt == 25:
                    raise e
                time.sleep(1.0)

    print(f"[YOLO] Đang nạp mô hình: {model_path}")
    model = YOLO(model_path)
    model.fuse()
    print("[YOLO] Nạp mô hình thành công")
    print("--------------------------------------------")

    # Khởi tạo mô hình YuNet và SFace dùng cho nhận diện danh tính và Auto-Relock
    if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
        print(f"LỖI: Không tìm thấy YuNet/SFace tại {YUNET_PATH} hoặc {SFACE_PATH}!")
        return
    detector = cv2.FaceDetectorYN_create(YUNET_PATH, "", (100, 100), score_threshold=0.6)
    recognizer = cv2.FaceRecognizerSF_create(SFACE_PATH, "")

    # Khởi tạo tracker & reader
    tracker = ProportionalTracker(ESP32_IP, UDP_PORT, detector, recognizer)
    reader = LatestFrameReader(STREAM_URL)
    reader.start()

    cmd_vietnamese = {
        "LEFT": "SANG TRÁI",
        "RIGHT": "SANG PHẢI",
        "UP": "LÊN",
        "DOWN": "XUỐNG",
        "FORWARD": "TIẾN",
        "BACKWARD": "LÙI",
        "ROTATE": "XOAY VÒNG",
        "ROTATE_LEFT": "XOAY TRÁI",
        "ROTATE_RIGHT": "XOAY PHẢI",
        "IDLE": "ĐỨNG YÊN",
        "TRACKING OFF": "TẮT BÁM ĐUỔI"
    }

    # ---- LUỒNG SUY LUẬN YOLO CHẠY NGẦM ----
    def yolo_worker():
        global yolo_detections, yolo_inf_ms
        print("[YOLO] Background inference thread started")
        last_yolo_fid = -1
        while reader.running:
            frame_img, fid = reader.read()
            if frame_img is not None and fid > last_yolo_fid:
                last_yolo_fid = fid
                t0 = time.monotonic()
                results = model(frame_img, verbose=False)
                inf_time = (time.monotonic() - t0) * 1000
                
                dets = []
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf   = float(box.conf[0])
                        if conf >= CONF_THRES and cls_id == FACE_CLS:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            dets.append((x1, y1, x2, y2))
                
                with yolo_lock:
                    yolo_detections = dets
                    yolo_inf_ms = inf_time
            else:
                time.sleep(0.002)

    yolo_thread = threading.Thread(target=yolo_worker, daemon=True)
    yolo_thread.start()

    # ---- KHỞI CHẠY QT APPLICATION ----
    app = QApplication(sys.argv)
    window = MainWindow(model, tracker, reader, cmd_vietnamese)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
