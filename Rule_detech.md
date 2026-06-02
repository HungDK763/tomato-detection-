# Rule Detection & Communication Protocol

## 📋 Tổng Quan
**Tomato AI Vision Robot Controller** — ứng dụng phát hiện cà chua bằng YOLO, điều khiển robot qua UART/COM port.

---

## 🏗️ Thành Phần Chính

### 1. **Resource Path Handler**
```python
def resource_path(relative_path: str) -> str
```
- Hỗ trợ chạy từ cả `.py` (source) và `.exe` (PyInstaller bundle)
- Khi `.exe`: lấy path từ thư mục giải nén `sys._MEIPASS`
- Khi `.py`: lấy path từ thư mục chứa script

---

### 2. **Class Configuration Mapping**
**KEYWORD_MAP** — tự động gán cấu hình cho mỗi class model:
| Keyword | BGR Color | Hex UI | Tên Việt | UART Type |
|---------|-----------|--------|----------|-----------|
| ripe, red, chin | (40, 40, 220) | #e74c3c | Chín | **1** |
| unripe, yellow, uong | (0, 200, 220) | #f1c40f | Ương | **2** |
| green, xanh | (50, 200, 50) | #2ecc71 | Xanh | **3** |

**Cơ chế**: `resolve_class_config()` tự động map tên class model → config (không cần hardcode)

---

### 3. **YOLO Detection Pipeline**
```
Đọc frame camera → Resize to (600×340) → YOLO inference (conf=0.3)
  ↓
Extract boxes: x1,y1,x2,y2 + class_id + confidence
  ↓
Scale lại toạ độ từ 600×340 → kích thước gốc
  ↓
Tính toán: cx, cy (tâm), area (diện tích)
```

---

### 4. **Target Selection Logic**
**Tìm mục tiêu (target) gần **tâm ảnh** nhất** trong các detection hợp lệ:
```python
# Chỉ xét các detection thuộc loại được quét (ripe/unripe/green)
candidates = [box for box in all_boxes if box.class_name in allowed_classes]

if candidates:
    # Tìm detection gần tâm ảnh nhất (minimize khoảng cách Euclidean)
    img_cx, img_cy = orig_w // 2, orig_h // 2
    best = min(candidates, 
               key=lambda b: (b.cx - img_cx)² + (b.cy - img_cy)²)
else:
    best = None  # Không có target
```

---

## 🔌 UART Communication Protocol

### **Frame Format**
| Byte | Content | Kiểu | Giải Thích |
|------|---------|------|-----------|
| 0-1 | `0xFF 0xFF` | Fixed Header | Start frame |
| 2-3 | Center X | uint16 BE | Toạ độ X của tâm detection (0-65535) |
| 4-5 | Center Y | uint16 BE | Toạ độ Y của tâm detection (0-65535) |
| 6 | Type | uint8 | 1=Chín, 2=Ương, 3=Xanh, 0=Không có target |
| 7-8 | Size | uint16 BE | `min(area / 10, 65535)` — kích thước chuẩn hóa |
| 9 | `0x7F` | Fixed Footer | End frame |

**Tổng: 10 bytes**

### **Ví dụ**
- **Có target**: `FF FF 02 80 01 90 01 00 64 7F`
  - Center: X=640 (0x0280), Y=400 (0x0190)
  - Type=1 (Chín), Size=100
  
- **Không target**: `FF FF 00 00 00 00 00 00 00 7F`

### **Tần Suất Gửi**
- Gửi mỗi 3 frame (~ 30ms × 3 = 90ms interval ở 30fps)
- Được điều khiển bởi: `if self._frame_count % 3 == 0`

---

## 🎮 Chế Độ Quét (Scan Modes)

### **3 Chế Độ Chính**
| Chế Độ | UART Type | Tìm Kiếm | Nút UI |
|--------|-----------|----------|--------|
| **Ripe** | 1 | Quả Chín (đỏ) | 🔴 Scan Quả Chín |
| **Unripe** | 2 | Quả Ương (vàng) | 🟡 Scan Quả Ương |
| **Green** | 3 | Quả Xanh | 🟢 Scan Quả Xanh |

**Cơ chế**:
1. Người dùng chọn chế độ → `scan_mode` được set
2. App chỉ lấy detection thuộc loại được map với UART type đó
3. Trong các detection hợp lệ, chọn cái gần tâm ảnh nhất
4. Gửi UART frame với loại tương ứng

---

## 📷 Camera Management

### **Camera Selection Flow**
```
Scan cameras (index 0-4)
  ↓
Thử VideoCapture(i) → lưu những cái mở được
  ↓
ComboBox hiển thị các camera khả dụng
  ↓
User chọn + click "Áp Dụng"
  ↓
Release camera cũ → open camera mới
```

**Hiện tại**: Mặc định camera index 0, có thể switch via UI

---

## 📊 UI Components

| Group | Chức Năng |
|-------|----------|
| **Chế Độ Quét** | 3 nút mode (Chín/Ương/Xanh) |
| **Số Lượng Phát Hiện** | Đếm số detection theo từng loại |
| **Thông Tin Mục Tiêu** | Hiển thị: loại, tâm X/Y, size, confidence, UART hex |
| **Nguồn Camera** | Lựa chọn + áp dụng camera |
| **UART Port** | Chọn COM port (chỉ CH340/CP2102), baud rate, connect |

---

## 🔄 Frame Processing Loop

```
cap.read() ✓
  ↓
Resize → YOLO inference
  ↓
Đếm detection theo loại → update UI counters
  ↓
Vẽ bbox + label lên frame
  ↓
Lọc candidate theo chế độ quét
  ↓
Tìm target (gần tâm ảnh nhất) → Vẽ TARGET marker
  ↓
Build UART frame (hay no-target frame)
  ↓
Gửi UART (mỗi 3 frames)
  ↓
Update target info labels
  ↓
Vẽ FPS + mode text + counts
  ↓
Convert BGR → RGB → display QLabel
```

**Tần Suất**: ~30ms/frame (với timer = 30ms)

---

## ⚡ Serial Communication (UART Thread)

### **SerialWorker QThread**
- Chạy ở thread riêng (không block UI)
- Hỗ trợ:
  - **connect()**: mở cổng COM
  - **send()**: gửi data
  - **disconnect()**: đóng cổng
  - **is_connected**: kiểm tra trạng thái

### **Port Filtering**
Chỉ nhận cổng có driver: `CH340`, `CH341`, `CP2102`, `CP210x`, `CP2104`, `CP2105`

---

## 🎯 Key Points

1. **Dynamic Class Mapping**: Tên class model → tự động gán màu, type UART
2. **Center-based Target**: Chọn detection gần tâm ảnh nhất (không chọn lớn nhất)
3. **Scan Modes**: Lọc detection trước, rồi mới chọn target
4. **Protocol**: 10-byte UART frame cố định, gửi mỗi 3 frame
5. **Non-blocking**: Serial I/O ở thread riêng, UI không bị đóng băng
6. **Cross-platform**: Code hoạt động cả .py lẫn .exe (PyInstaller)

---

## 📝 Configuration Editing

Để thêm class mới hoặc thay đổi mapping, edit **KEYWORD_MAP**:
```python
KEYWORD_MAP = [
    ("keyword_in_model", (BGR_B, BGR_G, BGR_R), "#hex_color", "Tên Việt", uart_type),
    ...
]
```
App sẽ tự động nhận diện và áp dụng mà không cần code thêm.
