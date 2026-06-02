# ════════════════════════════════════════════════════════════════════════════════
# TOMATO AI VISION ROBOT CONTROLLER — Phát hiện cà chua bằng YOLO + Điều khiển Robot
# ════════════════════════════════════════════════════════════════════════════════

# Tắt GPU để chạy trên CPU (tiết kiệm tài nguyên trên thiết bị yếu)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Lưu ý: import torch TRƯỚC PyQt5 để tránh lỗi DLL 1114
import torch
import sys
import time
import cv2
import serial
import serial.tools.list_ports

# Import PyQt5 cho GUI
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout,
    QWidget, QPushButton, QComboBox, QGroupBox, QGridLayout,
    QStatusBar, QSizePolicy
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QTimer, Qt, QThread, pyqtSignal, QObject

# Import YOLO v8 từ Ultralytics
from ultralytics import YOLO


# ══════════════════════════════════════════════════════
#  FIX ĐƯỜNG DẪN — Hoạt động cả khi chạy từ .py lẫn .exe (PyInstaller bundle)
# ══════════════════════════════════════════════════════════════════════════════
def resource_path(relative_path: str) -> str:
    """
    Trả về đường dẫn tuyệt đối đến file resource (model, assets, v.v.)
    
    Cơ chế:
    - Khi chạy từ .exe (PyInstaller): lấy path từ sys._MEIPASS (thư mục tạm giải nén)
    - Khi chạy từ .py thường: lấy path từ thư mục chứa file script
    
    Tham số:
        relative_path: đường dẫn tương đối (ví dụ: "best.pt")
    
    Trả về:
        đường dẫn tuyệt đối đầy đủ
    """
    if hasattr(sys, '_MEIPASS'):
        # Đang chạy trong PyInstaller bundle → lấy từ thư mục giải nén
        return os.path.join(sys._MEIPASS, relative_path)
    # Đang chạy từ source .py → lấy từ thư mục hiện tại
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)


# ══════════════════════════════════════════════════════════════════════════════
#  CẤU HÌNH ĐỘNG — Tự động map tên class model → config màu, loại UART, tên Việt
#  
#  KEYWORD_MAP: Danh sách các keyword → cấu hình tương ứng
#  Hỗ trợ tên class tiếng Anh hoặc tiếng Việt bất kỳ
# ══════════════════════════════════════════════════════════════════════════════

# Mapping: (keyword_trong_tên_class, BGR_màu, hex_màu_UI, tên_Việt, UART_type)
# Hàm resolve_class_config() sẽ tìm keyword khớp trong tên class model
# và tự động gán config tương ứng — không cần hardcode từng class riêng lẻ
KEYWORD_MAP = [
    # (keyword,   BGR(B,G,R),        hex_color,  tên_Việt, uart_type)
    ("ripe",      (40,  40, 220),    "#e74c3c",  "Chin",   1),      # Quả chín (đỏ)
    ("chin",      (40,  40, 220),    "#e74c3c",  "Chin",   1),
    ("red",       (40,  40, 220),    "#e74c3c",  "Chin",   1),
    ("unripe",    (0,  200, 220),    "#f1c40f",  "Uong",   2),      # Quả ương (vàng)
    ("uong",      (0,  200, 220),    "#f1c40f",  "Uong",   2),
    ("yellow",    (0,  200, 220),    "#f1c40f",  "Uong",   2),
    ("green",     (50, 200,  50),    "#2ecc71",  "Xanh",   3),      # Quả xanh
    ("xanh",      (50, 200,  50),    "#2ecc71",  "Xanh",   3),
]

def resolve_class_config(model_names: dict) -> dict:
    """
    Tự động map tên class từ YOLO model → config (màu, loại, tên).
    
    Cơ chế:
    1. Duyệt qua từng class_name trong model.names
    2. Chuyển tên thành chữ thường để so sánh
    3. Tìm keyword khớp trong KEYWORD_MAP
    4. Gán config tương ứng (BGR, hex, tên Việt, uart_type)
    5. Nếu không khớp: gán mặc định (trắng, type=0)
    
    Tham số:
        model_names: dict từ YOLO model.names {class_id: class_name}
    
    Trả về:
        dict: {class_name_gốc: (BGR_tuple, hex_color, vi_name, uart_type)}
    """
    cfg = {}
    for idx, name in model_names.items():
        name_lower = name.lower()  # Chuyển tên thành chữ thường
        matched = False
        # Tìm keyword khớp trong KEYWORD_MAP
        for kw, bgr, hex_c, vi, utype in KEYWORD_MAP:
            if kw in name_lower:  # Nếu keyword có trong tên class
                cfg[name] = (bgr, hex_c, vi, utype)  # Gán config
                matched = True
                break
        if not matched:
            # Fallback: class không nhận ra → màu trắng, type=0 (unknown)
            cfg[name] = ((200, 200, 200), "#aaaaaa", name, 0)
    return cfg

# Danh sách chip USB-Serial được phép kết nối (có driver hỗ trợ)
# Chương trình sẽ lọc và chỉ hiện những cổng COM có driver này
ALLOWED_CHIPS = ["ch340", "ch341", "cp2102", "cp210x", "cp2104", "cp2105", "usb serial"]


# ══════════════════════════════════════════════════════
#  UART FRAME BUILDER — Xây dựng frame 10 bytes để gửi tới robot
# ══════════════════════════════════════════════════════════════════════════════

def build_uart_frame(cx, cy, t_type, area):
    """
    Xây dựng frame UART 10 bytes để gửi tọa độ target tới robot.
    
    Frame format:
    Byte 0-1:   0xFF 0xFF         (Header cố định)
    Byte 2-3:   Center X (BE)     (Tọa độ X của tâm detection)
    Byte 4-5:   Center Y (BE)     (Tọa độ Y của tâm detection)
    Byte 6:     Type (uint8)      (1=Chín, 2=Ương, 3=Xanh)
    Byte 7-8:   Size (BE)         (= min(area/10, 65535) - kích thước chuẩn hóa)
    Byte 9:     0x7F              (Footer cố định)
    
    Tham số:
        cx: tọa độ X tâm detection
        cy: tọa độ Y tâm detection
        t_type: loại quả (1/2/3 hay 0 nếu không có target)
        area: diện tích bounding box (pixel²)
    
    Trả về:
        bytes: frame 10 bytes sẵn sàng để gửi
    """
    # Tính size chuẩn hóa: chia cho 10 để scale down, giới hạn ≤ 65535
    size = min(area // 10, 65535)
    # Build frame: header + cx(BE) + cy(BE) + type + size(BE) + footer
    return bytes([
        0xFF, 0xFF,                    # Header
        (cx >> 8) & 0xFF, cx & 0xFF,   # Center X (Big-Endian 16-bit)
        (cy >> 8) & 0xFF, cy & 0xFF,   # Center Y (Big-Endian 16-bit)
        t_type,                        # Type (1/2/3/0)
        (size >> 8) & 0xFF, size & 0xFF,  # Size (Big-Endian 16-bit)
        0x7F                           # Footer
    ])

def build_no_target_frame():
    """
    Xây dựng frame "không có target" (tọa độ và loại đều = 0).
    
    Được gửi khi chương trình:
    - Không tìm thấy detection nào khớp với scan mode
    - Hoặc chưa chọn chế độ quét
    
    Frame: FF FF 00 00 00 00 00 00 00 7F
    """
    return bytes([0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7F])


# ══════════════════════════════════════════════════════════════════════════════
#  SERIAL WORKER — QThread riêng để gửi dữ liệu UART (không block UI)
# ══════════════════════════════════════════════════════════════════════════════

class SerialWorker(QObject):
    """
    Worker chạy ở thread riêng để quản lý kết nối UART/COM port.
    
    Lợi ích:
    - Gửi data không bị delay
    - UI luôn responsive, không bị freeze
    - Hỗ trợ kết nối/ngắt kết nối an toàn
    
    Signals:
        status_signal: phát tín hiệu trạng thái kết nối (msg, color_hex)
        finished: phát khi worker kết thúc
    """
    
    # Signal để cập nhật UI (msg, color_hex)
    status_signal = pyqtSignal(str, str)
    # Signal để báo rằng worker đã kết thúc
    finished      = pyqtSignal()

    def __init__(self, port, baud):
        """
        Khởi tạo worker.
        
        Tham số:
            port: tên cổng COM (ví dụ: "COM3")
            baud: baud rate (ví dụ: 115200)
        """
        super().__init__()
        self.port = port
        self.baud = baud
        self._ser  = None          # Đối tượng serial.Serial
        self._running = False      # Cờ để kiểm tra trạng thái

    def connect(self):
        """
        Mở kết nối tới cổng COM.
        Được gọi bởi QThread.started signal.
        
        Nếu thành công: phát status_signal màu xanh
        Nếu thất bại: phát status_signal màu đỏ và báo finished
        """
        try:
            # Mở cổng với timeout 50ms read, 100ms write
            self._ser = serial.Serial(self.port, self.baud,
                                      timeout=0.05, write_timeout=0.1)
            self._running = True
            # Phát tín hiệu thành công (màu xanh)
            self.status_signal.emit(f"🟢  {self.port} @ {self.baud} bps", "#2ecc71")
        except Exception as e:
            # Phát tín hiệu lỗi (màu đỏ)
            self.status_signal.emit(f"❌  {e}", "#e74c3c")
            self.finished.emit()

    def send(self, data: bytes):
        """
        Gửi data qua cổng serial.
        
        Tham số:
            data: bytes cần gửi
        
        Cơ chế: kiểm tra _running & _ser.is_open trước khi gửi
        Nếu có lỗi: phát tín hiệu cảnh báo nhưng không thoát
        """
        if self._running and self._ser and self._ser.is_open:
            try:
                self._ser.write(data)  # Gửi dữ liệu
            except Exception as e:
                # Phát cảnh báo (màu cam) nhưng tiếp tục
                self.status_signal.emit(f"⚠️  Lỗi gửi: {e}", "#e67e22")

    def disconnect(self):
        """
        Ngắt kết nối cổng COM.
        Được gọi từ main thread khi user click "Ngắt Kết Nối".
        """
        self._running = False      # Set cờ dừng
        try:
            # Đóng port nếu mở
            if self._ser and self._ser.is_open:
                self._ser.close()
        except Exception:
            pass
        # Phát tín hiệu ngắt kết nối (màu xám)
        self.status_signal.emit("⚫  Đã ngắt kết nối", "#888888")
        self.finished.emit()

    @property
    def is_connected(self):
        """
        Kiểm tra xem có đang kết nối hay không.
        
        Trả về:
            True nếu đang kết nối, False nếu ngắt kết nối
        """
        return self._running and self._ser is not None and self._ser.is_open


# ══════════════════════════════════════════════════════
#  STYLESHEET
# ══════════════════════════════════════════════════════
STYLE = """
QMainWindow, QWidget#root { background: #12121f; }
QGroupBox {
    background: #1a1a2e; border: 1px solid #2a2a4a;
    border-radius: 10px; margin-top: 14px;
    padding: 10px 8px 8px 8px;
    color: #c8c8e0; font-weight: bold; font-size: 12px;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; color: #7f8cff; }
QLabel { color: #d0d0e8; }
QComboBox {
    background: #1e1e3a; color: #d0d0e8;
    border: 1px solid #3a3a6a; border-radius: 6px;
    padding: 5px 10px; font-size: 12px; min-height: 28px;
}
QComboBox:hover { border-color: #7f8cff; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background: #1e1e3a; color: #d0d0e8;
    selection-background-color: #3a3aff;
}
QPushButton {
    border-radius: 7px; font-size: 12px;
    font-weight: bold; padding: 7px 12px; min-height: 36px;
}
QPushButton#scan_ripe {
    background: #2e0505; color: #ff8080; border: 2px solid #e74c3c;
}
QPushButton#scan_ripe:hover   { background: #5c1010; }
QPushButton#scan_ripe:checked { background: #e74c3c; color: #120000; border-color: #fff; }

QPushButton#scan_unripe {
    background: #2e2600; color: #ffe066; border: 2px solid #f1c40f;
}
QPushButton#scan_unripe:hover   { background: #5c4a00; }
QPushButton#scan_unripe:checked { background: #f1c40f; color: #120e00; border-color: #fff; }

QPushButton#scan_green {
    background: #0d2e14; color: #5df075; border: 2px solid #2ecc71;
}
QPushButton#scan_green:hover   { background: #1a5c2a; }
QPushButton#scan_green:checked { background: #2ecc71; color: #061408; border-color: #fff; }

QPushButton#btn_connect {
    background: #1a1a3a; color: #7f8cff; border: 2px solid #7f8cff;
}
QPushButton#btn_connect:hover   { background: #2a2a5a; }
QPushButton#btn_connect:checked { background: #7f8cff; color: #0a0a1a; }

QPushButton#btn_refresh {
    background: #1a1a2e; color: #888; border: 1px solid #333;
    min-width:32px; max-width:32px; min-height:32px; max-height:32px;
    border-radius:16px; font-size:15px; padding:0;
}
QPushButton#btn_refresh:hover { background:#2a2a4a; color:#fff; }

QPushButton#btn_cam_apply {
    background: #0d2e14; color: #5df075; border: 2px solid #2ecc71;
    min-height: 34px;
}
QPushButton#btn_cam_apply:hover { background: #1a5c2a; }

QStatusBar { background:#0d0d1a; color:#666; font-size:11px; }
"""


# ══════════════════════════════════════════════════════
#  MAIN WINDOW
# ══════════════════════════════════════════════════════
class TomatoRobotApp(QMainWindow):
    """
    Ứng dụng chính: phát hiện cà chua + điều khiển robot.
    
    Chức năng chính:
    1. Load YOLO model và tự động map class configuration
    2. Quản lý camera (chọn, khởi động, xử lý frame)
    3. Chạy YOLO inference mỗi 30ms
    4. Lọc & chọn target (gần tâm ảnh nhất)
    5. Gửi UART frame tới robot (mỗi 3 frame)
    6. Hiển thị live view + thông tin detection
    """
    
    def __init__(self):
        super().__init__()
        # ═══════════════════════════════════════════
        # 1. CẤU HÌNH WINDOW
        # ═══════════════════════════════════════════
        self.setWindowTitle("🍅  Tomato AI Vision  —  Robot Controller")
        self.setGeometry(60, 40, 1240, 760)        # Vị trí & kích thước
        self.setStyleSheet(STYLE)                  # Áp dụng stylesheet

        # ═══════════════════════════════════════════
        # 2. LOAD YOLO MODEL
        # ═══════════════════════════════════════════
        # Dùng resource_path() để tương thích cả .py lẫn .exe
        self.model = YOLO(resource_path('best.pt'))

        # ═══════════════════════════════════════════
        # 3. TỰ ĐỘNG MAP CLASS CONFIGURATION
        # ═══════════════════════════════════════════
        # Gọi resolve_class_config() để tự động gán màu, loại, tên cho mỗi class
        self.class_cfg = resolve_class_config(self.model.names)
        print("[Model classes]", self.model.names)
        print("[Class config]",  self.class_cfg)

        # ═══════════════════════════════════════════
        # 4. XÂY DỰNG MAPPING: UART_TYPE → DANH SÁCH CLASS
        # ═══════════════════════════════════════════
        # Để nhanh chóng lọc class theo chế độ quét (ripe/unripe/green)
        # _type_to_classes[1] = ["ripe_tomato", ...] (UART type 1)
        # _type_to_classes[2] = ["unripe_tomato", ...] (UART type 2)
        # _type_to_classes[3] = ["green_tomato", ...] (UART type 3)
        self._type_to_classes = {1: [], 2: [], 3: []}
        for cname, (_, _, _, utype) in self.class_cfg.items():
            if utype in self._type_to_classes:
                self._type_to_classes[utype].append(cname)

        # ═══════════════════════════════════════════
        # 5. KHỞI TẠO CÁC BIẾN TRẠNG THÁI
        # ═══════════════════════════════════════════
        self.scan_mode: str | None = None          # "ripe" | "unripe" | "green" | None
        self._serial_worker = None                 # SerialWorker instance
        self._serial_thread = None                 # QThread để chạy worker
        self._frame_count   = 0                    # Đếm frame để gửi UART mỗi 3 frame
        self._current_cam_index = 0                # Index camera đang dùng

        # FPS counter
        self._fps_last_time = 0.0                  # Thời gian frame trước (perf_counter)
        self._fps_display   = 0.0                  # FPS hiện tại để hiển thị

        # ═══════════════════════════════════════════
        # 6. XÂY DỰNG GIAO DIỆN
        # ═══════════════════════════════════════════
        self._build_ui()

        # ═══════════════════════════════════════════
        # 7. KHỞI TẠO CAMERA VÀ TIMER
        # ═══════════════════════════════════════════
        # Mở camera mặc định (index 0)
        self.cap = cv2.VideoCapture(self._current_cam_index)
        
        # Tạo timer để gọi _update_frame() mỗi 30ms (~30fps)
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(30)                       # 30ms interval
        
        # Hiển thị thông tin model lên status bar
        self.statusBar().showMessage(
            f"Model loaded — classes: {list(self.model.names.values())}"
        )

    # ──────────────────────────────────────────
    #  BUILD UI
    # ──────────────────────────────────────────
    def _build_ui(self):
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        main = QHBoxLayout(root)
        main.setContentsMargins(12, 10, 12, 10)
        main.setSpacing(12)

        # Camera label
        left = QVBoxLayout()
        left.setSpacing(6)
        cam_title = QLabel("📷  Camera Live View")
        cam_title.setStyleSheet("color:#7f8cff; font-size:13px; font-weight:bold;")
        left.addWidget(cam_title)
        self.cam_label = QLabel()
        self.cam_label.setMinimumSize(800, 600)
        self.cam_label.setStyleSheet(
            "background:#000; border:2px solid #2a2a4a; border-radius:10px;")
        self.cam_label.setAlignment(Qt.AlignCenter)
        left.addWidget(self.cam_label, stretch=1)
        main.addLayout(left, stretch=4)

        # Panel phải
        right = QVBoxLayout()
        right.setSpacing(10)
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self._grp_scan())
        right.addWidget(self._grp_counts())
        right.addWidget(self._grp_target())
        right.addWidget(self._grp_camera())
        right.addWidget(self._grp_uart())
        right.addStretch()
        main.addLayout(right, stretch=1)

        self.setStatusBar(QStatusBar())

    def _grp_scan(self):
        grp = QGroupBox("Chế Độ Quét")
        lay = QVBoxLayout(grp)
        lay.setSpacing(7)
        self.btn_ripe   = QPushButton("🔴  Scan Quả Chín",  objectName="scan_ripe")
        self.btn_unripe = QPushButton("🟡  Scan Quả Ương",  objectName="scan_unripe")
        self.btn_green  = QPushButton("🟢  Scan Quả Xanh",  objectName="scan_green")
        for btn, mode in [(self.btn_ripe,"ripe"),
                          (self.btn_unripe,"unripe"),
                          (self.btn_green,"green")]:
            btn.setCheckable(True)
            btn.setMinimumHeight(42)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.clicked.connect(lambda _, m=mode: self._set_scan_mode(m))
            lay.addWidget(btn)
        return grp

    def _grp_counts(self):
        grp = QGroupBox("Số Lượng Phát Hiện")
        grid = QGridLayout(grp)
        grid.setSpacing(6)
        self._count_labels = {}
        for col, (key, text, color) in enumerate([
            ("ripe",   "🔴 Chín", "#e74c3c"),
            ("unripe", "🟡 Ương", "#f1c40f"),
            ("green",  "🟢 Xanh", "#2ecc71"),
        ]):
            t = QLabel(text)
            t.setAlignment(Qt.AlignCenter)
            t.setStyleSheet(f"color:{color}; font-size:11px; font-weight:bold;")
            v = QLabel("0")
            v.setAlignment(Qt.AlignCenter)
            v.setStyleSheet(
                f"color:{color}; font-size:26px; font-weight:bold;"
                f"background:#0d0d1a; border:1px solid {color}44;"
                f"border-radius:6px; padding:4px;")
            grid.addWidget(t, 0, col)
            grid.addWidget(v, 1, col)
            self._count_labels[key] = v
        return grp

    def _grp_target(self):
        grp = QGroupBox("Thông Tin Mục Tiêu (Lớn Nhất)")
        grid = QGridLayout(grp)
        grid.setSpacing(6)
        grid.setColumnStretch(1, 1)

        def key_lbl(t):
            l = QLabel(t)
            l.setStyleSheet("color:#888; font-size:11px;")
            return l

        def val_lbl():
            l = QLabel("—")
            l.setStyleSheet(
                "background:#0d0d1a; border:1px solid #2a2a4a; border-radius:5px;"
                "padding:3px 8px; font-family:Consolas,monospace; "
                "font-size:12px; color:#7f8cff;")
            l.setAlignment(Qt.AlignCenter)
            return l

        self.lbl_ttype     = val_lbl()
        self.lbl_cx        = val_lbl()
        self.lbl_cy        = val_lbl()
        self.lbl_size      = val_lbl()
        self.lbl_conf      = val_lbl()
        self.lbl_frame_hex = QLabel("—")
        self.lbl_frame_hex.setStyleSheet(
            "color:#f39c12; font-family:Consolas,monospace; font-size:10px;"
            "background:#080810; border:1px solid #2a2a1a; "
            "border-radius:4px; padding:4px;")
        self.lbl_frame_hex.setWordWrap(True)

        for i, (k, v) in enumerate([
            ("Loại quả:",      self.lbl_ttype),
            ("Tâm X (px):",    self.lbl_cx),
            ("Tâm Y (px):",    self.lbl_cy),
            ("Size (uint16):", self.lbl_size),
            ("Confidence:",    self.lbl_conf),
            ("UART Frame:",    self.lbl_frame_hex),
        ]):
            grid.addWidget(key_lbl(k), i, 0)
            grid.addWidget(v,          i, 1)
        return grp

    # ──────────────────────────────────────────
    #  GROUP CAMERA SELECTION
    # ──────────────────────────────────────────
    def _grp_camera(self):
        grp = QGroupBox("Nguồn Camera")
        lay = QVBoxLayout(grp)
        lay.setSpacing(7)

        row = QHBoxLayout()
        lbl = QLabel("Cam:"); lbl.setFixedWidth(40)
        self.combo_cam = QComboBox()
        btn_scan = QPushButton("↻", objectName="btn_refresh")
        btn_scan.setToolTip("Quét lại các camera khả dụng (index 0–4)")
        btn_scan.clicked.connect(self._scan_cameras)
        row.addWidget(lbl)
        row.addWidget(self.combo_cam, stretch=1)
        row.addWidget(btn_scan)
        lay.addLayout(row)

        self.btn_cam_apply = QPushButton("📷  Áp Dụng Camera", objectName="btn_cam_apply")
        self.btn_cam_apply.setMinimumHeight(36)
        self.btn_cam_apply.clicked.connect(self._apply_camera)
        lay.addWidget(self.btn_cam_apply)

        self.lbl_cam_st = QLabel("📷  Camera 0 đang dùng")
        self.lbl_cam_st.setAlignment(Qt.AlignCenter)
        self.lbl_cam_st.setStyleSheet("color:#2ecc71; font-size:11px;")
        lay.addWidget(self.lbl_cam_st)

        self._scan_cameras()
        return grp

    def _scan_cameras(self):
        """
        Quét những camera khả dụng (index 0-4) và thêm vào combo box.
        
        Cơ chế:
        1. Xóa danh sách camera cũ
        2. Thử mở từng camera cv2.VideoCapture(i) với i = 0, 1, 2, 3, 4
        3. Nếu mở được → thêm vào danh sách
        4. Cập nhật combo box với danh sách tìm được
        5. Highlight camera hiện tại bằng dấu "✔"
        
        Lưu ý: Camera hiện tại sẽ không bị release, chỉ thử open các camera khác
        """
        self.combo_cam.clear()
        found = []
        # Quét index 0-4
        for i in range(5):
            if i == self._current_cam_index:
                # Không release camera đang dùng
                found.append(i)
                continue
            # Thử mở camera
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append(i)
                cap.release()  # Đóng sau khi kiểm tra

        # Cập nhật combo box
        if found:
            for i in found:
                marker = "  ✔" if i == self._current_cam_index else ""
                self.combo_cam.addItem(f"Camera {i}{marker}", i)
            # Highlight camera hiện tại
            for j in range(self.combo_cam.count()):
                if self.combo_cam.itemData(j) == self._current_cam_index:
                    self.combo_cam.setCurrentIndex(j)
                    break
        else:
            self.combo_cam.addItem("(Không tìm thấy camera)", None)

    def _apply_camera(self):
        """
        Chuyển đổi sang camera được chọn trong combo box.
        
        Quy trình:
        1. Lấy camera index từ combo box
        2. Nếu invalid → hiển thị cảnh báo
        3. Nếu trùng camera hiện tại → return (không cần đổi)
        4. Stop timer
        5. Release camera cũ
        6. Mở camera mới
        7. Update UI + scan lại list camera
        8. Start timer lại
        """
        cam_index = self.combo_cam.currentData()
        if cam_index is None:
            self.lbl_cam_st.setText("⚠️  Không có camera hợp lệ!")
            self.lbl_cam_st.setStyleSheet("color:#e67e22; font-size:11px;")
            return
        if cam_index == self._current_cam_index:
            self.lbl_cam_st.setText(f"📷  Camera {cam_index} đang dùng (không đổi)")
            self.lbl_cam_st.setStyleSheet("color:#888; font-size:11px;")
            return

        # Dừng timer để không gọi _update_frame
        self.timer.stop()
        self.cap.release()

        # Thử mở camera mới
        new_cap = cv2.VideoCapture(cam_index)
        if new_cap.isOpened():
            self.cap = new_cap
            self._current_cam_index = cam_index
            self.lbl_cam_st.setText(f"📷  Camera {cam_index} đang dùng")
            self.lbl_cam_st.setStyleSheet("color:#2ecc71; font-size:11px;")
            self.statusBar().showMessage(f"Đã chuyển sang Camera {cam_index}")
            self._scan_cameras()  # Quét lại list camera
        else:
            # Mở thất bại → restore camera cũ
            new_cap.release()
            self.cap = cv2.VideoCapture(self._current_cam_index)
            self.lbl_cam_st.setText(f"❌  Không mở được Camera {cam_index}!")
            self.lbl_cam_st.setStyleSheet("color:#e74c3c; font-size:11px;")

        # Khởi động timer lại
        self.timer.start(30)

    # ──────────────────────────────────────────
    #  UART
    # ──────────────────────────────────────────
    def _grp_uart(self):
        grp = QGroupBox("Kết Nối UART / COM Port")
        lay = QVBoxLayout(grp)
        lay.setSpacing(7)

        row1 = QHBoxLayout()
        lbl1 = QLabel("Port:"); lbl1.setFixedWidth(48)
        self.combo_port = QComboBox()
        btn_ref = QPushButton("↻", objectName="btn_refresh")
        btn_ref.setToolTip("Làm mới — chỉ hiện CH340/CP2102")
        btn_ref.clicked.connect(self._refresh_ports)
        row1.addWidget(lbl1)
        row1.addWidget(self.combo_port, stretch=1)
        row1.addWidget(btn_ref)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        lbl2 = QLabel("Baud:"); lbl2.setFixedWidth(48)
        self.combo_baud = QComboBox()
        for b in ["9600","19200","38400","57600","115200","230400"]:
            self.combo_baud.addItem(b)
        self.combo_baud.setCurrentText("115200")
        row2.addWidget(lbl2)
        row2.addWidget(self.combo_baud, stretch=1)
        lay.addLayout(row2)

        self.btn_connect = QPushButton("🔌  Kết Nối", objectName="btn_connect")
        self.btn_connect.setCheckable(True)
        self.btn_connect.setMinimumHeight(38)
        self.btn_connect.clicked.connect(self._toggle_serial)
        lay.addWidget(self.btn_connect)

        self.lbl_serial_st = QLabel("⚫  Chưa kết nối")
        self.lbl_serial_st.setAlignment(Qt.AlignCenter)
        self.lbl_serial_st.setStyleSheet("color:#888; font-size:11px;")
        lay.addWidget(self.lbl_serial_st)

        note = QLabel("⚠ Chỉ nhận CH340 / CP2102")
        note.setStyleSheet("color:#555; font-size:10px;")
        note.setAlignment(Qt.AlignCenter)
        lay.addWidget(note)

        self._refresh_ports()
        return grp

    def _refresh_ports(self):
        """
        Quét lại danh sách COM port và cập nhật combo box.
        
        Cơ chế:
        1. Lấy danh sách tất cả COM port từ serial.tools.list_ports.comports()
        2. Lọc chỉ những port có driver được phép (CH340, CP2102, v.v.)
        3. Kiểm tra description + hwid để phát hiện chip
        4. Thêm vào combo box
        5. Nếu không tìm thấy → hiển thị "(Không tìm thấy CH340/CP2102)"
        
        Lợi ích:
        - Tránh user kết nối nhầm sang port không phải là USB-Serial
        - Chỉ hiện những port thực sự hỗ trợ
        """
        self.combo_port.clear()
        found = []
        # Lấy tất cả COM port
        for p in serial.tools.list_ports.comports():
            # Kết hợp description + hwid để check chip loại
            combined = ((p.description or "") + " " + (p.hwid or "")).lower()
            # Kiểm tra xem có chip được phép không
            if any(chip in combined for chip in ALLOWED_CHIPS):
                found.append(p)
        
        # Thêm vào combo box
        if found:
            for p in found:
                self.combo_port.addItem(f"{p.device} — {p.description}", p.device)
        else:
            self.combo_port.addItem("(Không tìm thấy CH340/CP2102)", None)

    def _toggle_serial(self):
        """
        Toggle kết nối/ngắt kết nối serial port.
        
        Nếu button không checked → kết nối:
        1. Lấy port và baud rate từ combo box
        2. Tạo QThread mới
        3. Tạo SerialWorker với port/baud
        4. Move worker vào thread
        5. Connect signals
        6. Start thread (sẽ gọi worker.connect())
        7. Update UI (disable port/baud combo, change button text)
        
        Nếu button checked → ngắt kết nối:
        1. Gọi worker.disconnect()
        2. Set worker = None
        3. Update UI (enable port/baud combo, change button text)
        """
        if self.btn_connect.isChecked():
            # ─────────────────────────────────────────
            # KẾT NỐI
            # ─────────────────────────────────────────
            port_data = self.combo_port.currentData()
            if not port_data:
                self._set_serial_status("⚠️  Không có cổng hợp lệ!", "#e67e22")
                self.btn_connect.setChecked(False)
                return
            baud = int(self.combo_baud.currentText())
            
            # Tạo thread mới
            self._serial_thread = QThread()
            # Tạo worker
            self._serial_worker = SerialWorker(port_data, baud)
            # Move worker vào thread
            self._serial_worker.moveToThread(self._serial_thread)
            # Connect signals
            self._serial_worker.status_signal.connect(self._set_serial_status)
            self._serial_worker.finished.connect(self._serial_thread.quit)
            # Khi thread start → gọi worker.connect()
            self._serial_thread.started.connect(self._serial_worker.connect)
            # Start thread
            self._serial_thread.start()
            
            # Update UI
            self.btn_connect.setText("🔴  Ngắt Kết Nối")
            self.combo_port.setEnabled(False)
            self.combo_baud.setEnabled(False)
        else:
            # ─────────────────────────────────────────
            # NGẮT KẾT NỐI
            # ─────────────────────────────────────────
            if self._serial_worker:
                self._serial_worker.disconnect()
            self._serial_worker = None
            
            # Update UI
            self.btn_connect.setText("🔌  Kết Nối")
            self.combo_port.setEnabled(True)
            self.combo_baud.setEnabled(True)

    def _set_serial_status(self, msg: str, color: str):
        """
        Cập nhật label trạng thái serial (được gọi từ SerialWorker signal).
        
        Tham số:
            msg: thông điệp trạng thái
            color: màu hex để hiển thị
        """
        self.lbl_serial_st.setText(msg)
        self.lbl_serial_st.setStyleSheet(f"color:{color}; font-size:11px;")

    def _send_uart(self, data: bytes):
        """
        Gửi data qua cổng serial (nếu đang kết nối).
        
        Tham số:
            data: bytes cần gửi (10-byte UART frame)
        
        Cơ chế: kiểm tra xem worker có kết nối hay không trước khi gửi
        """
        if self._serial_worker and self._serial_worker.is_connected:
            self._serial_worker.send(data)

    # ══════════════════════════════════════════════════════════════════════════════
    #  SCAN MODE — Chế độ quét (Chín/Ương/Xanh)
    # ══════════════════════════════════════════════════════════════════════════════
    def _set_scan_mode(self, mode: str):
        """
        Thiết lập chế độ quét mục tiêu.
        
        Tham số:
            mode: "ripe", "unripe", hoặc "green"
        
        Tác dụng:
        - Set self.scan_mode = mode
        - Cập nhật UI: highlight nút mode tương ứng
        - Cập nhật status bar
        
        Lưu ý: Chỉ những detection thuộc loại này mới được xét để làm target
        """
        self.scan_mode = mode
        # Cập nhật trạng thái button (checked/unchecked)
        self.btn_ripe.setChecked(mode == "ripe")
        self.btn_unripe.setChecked(mode == "unripe")
        self.btn_green.setChecked(mode == "green")
        # Hiển thị thông điệp trên status bar
        names = {"ripe":"Quả Chín 🔴","unripe":"Quả Ương 🟡","green":"Quả Xanh 🟢"}
        self.statusBar().showMessage(f"Chế độ: {names[mode]}  —  Đang quét...")

    def _get_uart_type_for_mode(self):
        """
        Trả về UART type tương ứng với scan_mode hiện tại.
        
        Map:
        - "ripe" → 1
        - "unripe" → 2
        - "green" → 3
        - None (không chọn mode) → 0
        
        Trả về:
            int: UART type (0-3)
        """
        return {"ripe": 1, "unripe": 2, "green": 3}.get(self.scan_mode, 0)

    def _get_allowed_classes(self):
        """
        Trả về danh sách class được phép trong chế độ quét hiện tại.
        
        Ví dụ:
        - Nếu scan_mode = "ripe" → trả về ["ripe_tomato", "red_tomato", ...]
        - Nếu không chọn mode → trả về [] (danh sách trống)
        
        Trả về:
            list: danh sách tên class
        """
        if not self.scan_mode:
            return []
        target_type = self._get_uart_type_for_mode()
        return self._type_to_classes.get(target_type, [])

    # ══════════════════════════════════════════════════════════════════════════════
    #  CAMERA LOOP — Xử lý frame mỗi 30ms (chính là "trái tim" của chương trình)
    # ══════════════════════════════════════════════════════════════════════════════
    def _update_frame(self):
        """
        Hàm được gọi mỗi 30ms bởi QTimer (timer.timeout).
        
        Quy trình xử lý:
        1. Đọc frame từ camera
        2. Resize & YOLO inference
        3. Scale lại tọa độ detection
        4. Đếm detection theo từng loại
        5. Vẽ bbox cho tất cả detection
        6. Lọc candidate theo scan mode
        7. Chọn target (gần tâm ảnh nhất)
        8. Build UART frame & gửi (mỗi 3 frame)
        9. Cập nhật UI
        10. Hiển thị frame lên screen
        """
        # ───────────────────────────────────────────────────────────────
        # BƯỚC 1: ĐỌC FRAME TỪ CAMERA
        # ───────────────────────────────────────────────────────────────
        ret, frame = self.cap.read()
        if not ret:  # Nếu không đọc được frame (camera bị ngắt)
            return

        self._frame_count += 1  # Tăng bộ đếm frame

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 2: TÍNH TOÁN FPS
        # ───────────────────────────────────────────────────────────────
        now = time.perf_counter()  # Thời gian hiện tại
        if self._fps_last_time > 0:
            # FPS = 1 / (thời gian giữa 2 frame)
            self._fps_display = 1.0 / (now - self._fps_last_time)
        self._fps_last_time = now

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 3: RESIZE FRAME & YOLO INFERENCE
        # ───────────────────────────────────────────────────────────────
        # Resize frame từ kích thước gốc (ví dụ 720×480) → 600×340
        # để YOLO inference nhanh hơn (giảm tính toán)
        frame_resized = cv2.resize(frame, (600, 340))
        
        # Chạy YOLO model với confidence threshold = 0.3 (lấy detection có tự tin ≥ 30%)
        # verbose=False để không in log
        results = self.model(frame_resized, conf=0.3, verbose=False)

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 4: TÍNH TOÁN SCALE FACTOR (để scale lại tọa độ)
        # ───────────────────────────────────────────────────────────────
        orig_h, orig_w = frame.shape[:2]  # Lấy kích thước gốc của frame
        # Scale factor để chuyển từ 600×340 → kích thước gốc
        scale_x = orig_w / 600
        scale_y = orig_h / 340

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 5: XỬLY DETECTION RESULTS
        # ───────────────────────────────────────────────────────────────
        # Biến để đếm số detection theo loại (ripe/unripe/green)
        counts = {"ripe": 0, "unripe": 0, "green": 0}
        # Danh sách lưu tất cả detection dưới dạng: (x1, y1, x2, y2, class_name, conf, area, cx, cy)
        all_boxes = []

        # Duyệt qua từng result (frame) từ YOLO
        for r in results:
            # Duyệt qua từng bounding box trong result
            for box in r.boxes:
                # Lấy tọa độ bbox trong frame resized (600×340)
                coords = box.xyxy[0] if len(box.xyxy.shape) > 1 else box.xyxy
                x1r, y1r, x2r, y2r = map(int, coords)

                # Scale lại tọa độ từ 600×340 → kích thước gốc
                x1 = int(x1r * scale_x)
                y1 = int(y1r * scale_y)
                x2 = int(x2r * scale_x)
                y2 = int(y2r * scale_y)

                # Lấy thông tin: class_id, class_name, confidence
                cls_id     = int(box.cls)
                class_name = self.model.names[cls_id]
                conf_val   = float(box.conf)
                
                # Tính diện tích & tâm bounding box
                area       = (x2 - x1) * (y2 - y1)
                cx         = (x1 + x2) // 2  # Tâm X
                cy         = (y1 + y2) // 2  # Tâm Y

                # Lấy config (màu, loại, tên) từ class_name
                cfg = self.class_cfg.get(class_name)
                if cfg:
                    utype = cfg[3]  # uart_type: 1, 2, 3, hoặc 0
                    # Map uart_type → key trong counts dict
                    key_map = {1:"ripe", 2:"unripe", 3:"green"}
                    key = key_map.get(utype)
                    if key:
                        counts[key] = counts.get(key, 0) + 1  # Tăng số lượng

                # Thêm detection vào danh sách
                all_boxes.append((x1, y1, x2, y2, class_name, conf_val, area, cx, cy))

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 6: CẬP NHẬT UI - HIỂN THỊ SỐ LƯỢNG DETECTION
        # ───────────────────────────────────────────────────────────────
        for key, lbl in self._count_labels.items():
            lbl.setText(str(counts.get(key, 0)))  # Cập nhật label hiển thị số lượng

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 7: VẼ TẤT CẢ BOUNDING BOX LÊN FRAME
        # ───────────────────────────────────────────────────────────────
        for (x1, y1, x2, y2, cname, conf_v, area, cx, cy) in all_boxes:
            cfg = self.class_cfg.get(cname)
            if not cfg:
                continue
            bgr, hex_c, vi_name, _ = cfg

            # Vẽ bounding box (hình chữ nhật)
            cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)

            # Vẽ label (tên + confidence) phía trên box
            label_txt = f"{vi_name}  {conf_v:.2f}"
            (tw, th), _ = cv2.getTextSize(
                label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ly = max(y1 - 4, th + 6)
            # Vẽ nền cho label (hình chữ nhật)
            cv2.rectangle(frame,
                          (x1, ly - th - 5), (x1 + tw + 8, ly + 2),
                          bgr, -1)
            # Viết text label
            cv2.putText(frame, label_txt, (x1 + 4, ly - 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (0, 0, 0), 1, cv2.LINE_AA)

            # Vẽ thông tin size & tọa độ dưới box
            size_val = min(area // 10, 65535)
            cv2.putText(frame, f"S:{size_val}", (x2 - 64, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, bgr, 1, cv2.LINE_AA)
            cv2.putText(frame, f"({cx},{cy})", (x1, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, bgr, 1, cv2.LINE_AA)

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 8: LỌC CANDIDATE THEO SCAN MODE
        # ───────────────────────────────────────────────────────────────
        # Lấy danh sách class được phép (dựa trên scan_mode)
        allowed = self._get_allowed_classes()
        # Lọc chỉ những detection có class_name trong danh sách cho phép
        candidates = [b for b in all_boxes if b[4] in allowed]

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 9: CHỌN TARGET (GẦN TÂM ẢNH NHẤT)
        # ───────────────────────────────────────────────────────────────
        # Tìm detection gần tâm ảnh nhất trong candidates
        if candidates:
            img_cx = orig_w // 2  # Tâm ảnh X
            img_cy = orig_h // 2  # Tâm ảnh Y
            # Chọn detection có khoảng cách Euclidean nhỏ nhất tới tâm ảnh
            best = min(
                candidates,
                key=lambda b: (b[7] - img_cx) ** 2 + (b[8] - img_cy) ** 2
            )
        else:
            best = None  # Không có target

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 10A: NẾU CÓ TARGET
        # ───────────────────────────────────────────────────────────────
        if best:
            x1, y1, x2, y2, cname, conf_v, area, cx, cy = best
            bgr, hex_c, vi_name, t_type = self.class_cfg[cname]

            # Vẽ target marker: hình vuông dày 4px
            cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 4)
            
            # Vẽ dấu tạo ở tâm target: 2 vòng tròn (trắng + màu) + 2 đường gạch
            cv2.circle(frame, (cx, cy), 9, (255, 255, 255), -1)  # Vòng ngoài trắng
            cv2.circle(frame, (cx, cy), 6, bgr, -1)              # Vòng trong màu
            cv2.line(frame, (cx-24, cy), (cx+24, cy), bgr, 1)    # Đường ngang
            cv2.line(frame, (cx, cy-24), (cx, cy+24), bgr, 1)    # Đường dọc
            
            # Viết chữ "TARGET" phía trên box
            cv2.putText(frame, "TARGET", (x1, max(y1-26, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2, cv2.LINE_AA)

            # In thông tin ra console (debug)
            print(f"Robot Go To -> X: {cx}, Y: {cy}  [{vi_name} conf:{conf_v:.2f}]")

            # ─────────────────────────────────────────────────────────
            # Cập nhật UI: hiển thị thông tin target
            # ─────────────────────────────────────────────────────────
            size_val = min(area // 10, 65535)
            self.lbl_ttype.setText(vi_name)
            self.lbl_ttype.setStyleSheet(
                f"background:#0d0d1a; border:1px solid {hex_c}88;"
                f"border-radius:5px; padding:3px 8px;"
                f"font-family:Consolas; font-size:12px; color:{hex_c};")
            self.lbl_cx.setText(str(cx))
            self.lbl_cy.setText(str(cy))
            self.lbl_size.setText(str(size_val))
            self.lbl_conf.setText(f"{conf_v:.3f}")

            # ─────────────────────────────────────────────────────────
            # Build & gửi UART frame (mỗi 3 frame = ~90ms)
            # ─────────────────────────────────────────────────────────
            uart_bytes = build_uart_frame(cx, cy, t_type, area)
            # Hiển thị frame hex lên UI (để debug)
            self.lbl_frame_hex.setText(
                " ".join(f"{b:02X}" for b in uart_bytes))

            # Gửi mỗi 3 frame để tránh quá tải serial port
            if self._frame_count % 3 == 0:
                self._send_uart(uart_bytes)
        else:
            # ───────────────────────────────────────────────────────────
            # BƯỚC 10B: NẾU KHÔNG CÓ TARGET
            # ───────────────────────────────────────────────────────────
            # Xóa thông tin target trên UI
            for lbl in [self.lbl_cx, self.lbl_cy, self.lbl_size, self.lbl_conf]:
                lbl.setText("—")
            self.lbl_ttype.setText("—")
            self.lbl_ttype.setStyleSheet(
                "background:#0d0d1a; border:1px solid #2a2a4a;"
                "border-radius:5px; padding:3px 8px;"
                "font-family:Consolas; font-size:12px; color:#7f8cff;")
            # Hiển thị frame "no target"
            self.lbl_frame_hex.setText("FF FF 00 00 00 00 00 00 00 7F")
            
            # Gửi frame "no target" (mỗi 3 frame)
            if self._frame_count % 3 == 0:
                self._send_uart(build_no_target_frame())

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 11: VẼ OVERLAY TEXT (FPS, MODE, COUNTS)
        # ───────────────────────────────────────────────────────────────
        mode_txt = self.scan_mode.upper() if self.scan_mode else "NONE"
        
        # FPS display góc trên phải (với nền đen)
        fps_txt = f"FPS: {self._fps_display:.1f}"
        (fw, fh), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        fx = orig_w - fw - 10
        cv2.rectangle(frame, (fx - 4, 6), (fx + fw + 4, fh + 14), (0, 0, 0), -1)
        cv2.putText(frame, fps_txt, (fx, fh + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 128), 1, cv2.LINE_AA)

        # Mode hiện tại (góc trên trái)
        cv2.putText(frame, f"MODE: {mode_txt}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 200, 200), 1, cv2.LINE_AA)
        
        # Số lượng detection theo từng loại
        cv2.putText(frame,
            f"CHIN:{counts.get('ripe',0)}"
            f"  UONG:{counts.get('unripe',0)}"
            f"  XANH:{counts.get('green',0)}",
            (10, 44),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50,
            (200, 200, 200), 1, cv2.LINE_AA)

        # ───────────────────────────────────────────────────────────────
        # BƯỚC 12: CONVERT & HIỂN THỊ FRAME LÊN SCREEN
        # ───────────────────────────────────────────────────────────────
        # OpenCV dùng BGR, nhưng Qt dùng RGB → convert
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        # Tạo QImage từ dữ liệu RGB
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        # Hiển thị lên QLabel (tự động scale để vừa label)
        self.cam_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.cam_label.width(), self.cam_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def closeEvent(self, event):
        """
        Hàm được gọi khi user đóng cửa sổ chương trình.
        
        Công việc dọn dẹp:
        1. Dừng timer (để không còn gọi _update_frame)
        2. Đóng camera (release resource)
        3. Ngắt kết nối serial worker
        4. Đợi thread kết thúc
        5. Chấp nhận event (đóng cửa sổ)
        """
        self.timer.stop()          # Dừng timer
        self.cap.release()         # Đóng camera, giải phóng tài nguyên
        
        # Ngắt kết nối UART nếu đang kết nối
        if self._serial_worker:
            self._serial_worker.disconnect()
        
        # Đợi thread kết thúc (timeout 1000ms)
        if self._serial_thread:
            self._serial_thread.quit()
            self._serial_thread.wait(1000)
        
        # Chấp nhận event để đóng cửa sổ
        event.accept()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — Điểm vào của chương trình
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Khởi tạo Qt Application
    app = QApplication(sys.argv)
    # Đặt font mặc định cho toàn ứng dụng
    app.setFont(QFont("Segoe UI", 10))
    
    # Tạo cửa sổ chính (TomatoRobotApp)
    # Tất cả quá trình khởi tạo diễn ra trong __init__:
    # - Load YOLO model
    # - Build UI
    # - Mở camera mặc định
    # - Khởi động timer (30ms loop)
    win = TomatoRobotApp()
    
    # Hiển thị cửa sổ lên màn hình
    win.show()
    
    # Chạy event loop (chương trình sẽ chạy mãi cho tới khi user đóng cửa sổ)
    # Tất cả sự kiện (click button, timer timeout, v.v.) được xử lý ở đây
    sys.exit(app.exec_())


#endof file =)) 