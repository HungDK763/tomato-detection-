# 🍅 Giải Thích Chi Tiết Chương Trình Tomato AI Vision Robot Controller

## 📋 Tổng Quan
**Chương trình** là một ứng dụng phát hiện cà chua thực thời gian bằng YOLO v8, điều khiển robot qua cổng UART/COM port. Nó kết hợp:
- **PyQt5**: Giao diện đồ họa
- **OpenCV**: Xử lý video camera
- **YOLOv8**: Phát hiện đối tượng (cà chua)
- **Serial Communication**: Gửi tọa độ target tới robot qua UART

---

## 🎯 Quy Trình Hoạt Động Tổng Thể

```
┌─────────────────────────────────────────────────────────────┐
│  1. Khởi Động Ứng Dụng                                      │
│     - Load mô hình YOLO (best.pt)                           │
│     - Tự động map tên class từ model → config (màu, type)   │
│     - Mở camera mặc định (index 0)                          │
│     - Khởi động timer (update frame mỗi 30ms)              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  2. Vòng Lặp Xử Lý Frame (mỗi 30ms)                        │
│     a) Đọc frame từ camera                                  │
│     b) Resize frame → 600×340                               │
│     c) YOLO inference (confidence threshold = 0.3)          │
│     d) Xử lý kết quả detection                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  3. Lọc & Lựa Chọn Target                                  │
│     a) Đếm detection theo từng loại (Chín/Ương/Xanh)       │
│     b) Lọc theo scan mode (chỉ chọn loại cần tìm)         │
│     c) Chọn detection gần tâm ảnh nhất                      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  4. Vẽ & Hiển Thị                                           │
│     - Vẽ bounding box cho tất cả detection                  │
│     - Highlight target bằng hình vuông dày + dấu tạo        │
│     - Hiển thị thông tin (tọa độ, size, confidence, FPS)   │
│     - Cập nhật các label UI                                 │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  5. Gửi UART (mỗi 3 frame = ~90ms)                         │
│     - Build frame UART 10 bytes (header + data + footer)    │
│     - Gửi tọa độ (cx, cy), loại quả, size                  │
│     - Nếu không có target: gửi frame "no target"            │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔧 Chi Tiết Các Thành Phần Chính

### 1️⃣ **Resource Path Handler** (`resource_path`)
```
Mục đích: Tương thích cả chạy từ .py lẫn .exe (PyInstaller)
  ├─ Nếu .exe: lấy path từ sys._MEIPASS (thư mục giải nén)
  └─ Nếu .py: lấy path từ thư mục chứa script
```

### 2️⃣ **Class Configuration Mapping** (`KEYWORD_MAP` + `resolve_class_config`)
```
KEYWORD_MAP = [
    ("ripe",   BGR=(40,40,220),   hex="#e74c3c", vi="Chin",  uart_type=1),
    ("unripe", BGR=(0,200,220),   hex="#f1c40f", vi="Uong",  uart_type=2),
    ("green",  BGR=(50,200,50),   hex="#2ecc71", vi="Xanh",  uart_type=3),
    ...
]

Cơ chế tự động map:
  - YOLO model trả về class_name (ví dụ: "ripe_tomato", "green_fruit")
  - resolve_class_config() tìm keyword khớp trong tên class
  - Gán tự động: màu BGR, màu hex, tên Việt, UART type
  - Không cần hardcode từng class
```

### 3️⃣ **YOLO Detection Pipeline**
```
Đầu vào: frame camera (gốc: ~720×480)
  ↓
Resize → 600×340 (để YOLO inference nhanh)
  ↓
YOLO inference với confidence threshold = 0.3
  ↓
Lấy ra: bounding box (x1,y1,x2,y2) + class_id + confidence
  ↓
Scale lại tọa độ từ 600×340 → kích thước gốc (inverse resize)
  ↓
Tính toán: 
  - cx, cy = tâm của box
  - area = (x2-x1) × (y2-y1)
  ↓
Đưa vào all_boxes để xử lý tiếp
```

### 4️⃣ **Target Selection Logic** (Chọn mục tiêu gần tâm ảnh nhất)
```
Đầu vào: all_boxes (tất cả detection)
  ↓
Lọc candidates = chỉ những detection thuộc loại được scan
  (ví dụ: scan_mode="ripe" → chỉ lấy detection có uart_type=1)
  ↓
Nếu candidates trống:
  → best = None (không có target)
  ↓
Nếu candidates không trống:
  → Tính khoảng cách Euclidean từ tâm mỗi detection tới tâm ảnh
     distance = sqrt((cx - img_cx)² + (cy - img_cy)²)
  → best = detection có distance nhỏ nhất
  ↓
Kết quả: best là detection gần tâm ảnh nhất
```

### 5️⃣ **UART Frame Format** (10 bytes)
```
Byte 0-1:   0xFF 0xFF          (Fixed header)
Byte 2-3:   Center X (uint16 BE)
Byte 4-5:   Center Y (uint16 BE)
Byte 6:     Type (uint8)        [1=Chín, 2=Ương, 3=Xanh, 0=Không target]
Byte 7-8:   Size (uint16 BE)    [= min(area/10, 65535)]
Byte 9:     0x7F               (Fixed footer)

Ví dụ:
  Có target: FF FF 02 80 01 90 01 00 64 7F
    - Tâm: X=640 (0x0280), Y=400 (0x0190)
    - Loại: 1 (Chín)
    - Size: 100
  
  Không target: FF FF 00 00 00 00 00 00 00 7F
```

### 6️⃣ **Serial Communication (UART Thread)**
```
Chạy ở thread riêng (QThread) → không block UI
  ├─ connect(): mở cổng COM (baud rate: 9600-230400)
  ├─ send(): gửi data (10-byte frame)
  ├─ disconnect(): đóng cổng
  └─ is_connected: kiểm tra trạng thái
  
Port filtering: chỉ hiện những cổng có driver CH340/CP2102/CP210x
```

### 7️⃣ **Scan Modes (3 chế độ quét)**
```
┌─────────────────────────────────────────┐
│ Mode      │ UART Type │ Tìm Kiếm        │
├─────────────────────────────────────────┤
│ "ripe"    │    1      │ Quả Chín (đỏ)   │
│ "unripe"  │    2      │ Quả Ương (vàng) │
│ "green"   │    3      │ Quả Xanh        │
└─────────────────────────────────────────┘

Cơ chế hoạt động:
  1. User chọn chế độ → scan_mode được set
  2. _get_uart_type_for_mode() → lấy uart_type tương ứng
  3. _get_allowed_classes() → lấy danh sách tên class có uart_type đó
  4. Trong frame xử lý, chỉ chọn target từ những class được phép
```

### 8️⃣ **Camera Management**
```
Scan cameras (index 0-4):
  ├─ Thử mở từng camera bằng cv2.VideoCapture(i)
  ├─ Nếu mở được → thêm vào combo box
  └─ User chọn + áp dụng
  
Áp dụng camera mới:
  ├─ Stop timer
  ├─ Release camera cũ
  ├─ Mở camera mới
  ├─ Update lại combo box
  └─ Start timer lại
```

---

## 📊 UI Components

| Nhóm | Chức Năng |
|------|----------|
| **Chế Độ Quét** | 3 nút toggleable: Chín (🔴) / Ương (🟡) / Xanh (🟢) |
| **Số Lượng Phát Hiện** | Đếm & hiển thị số detection từng loại |
| **Thông Tin Mục Tiêu** | Loại, tâm (X,Y), size, confidence, UART hex |
| **Camera** | Chọn & áp dụng camera (quét mỗi 5 camera) |
| **UART Port** | Chọn COM port, baud rate, kết nối |
| **Live View** | Hiển thị frame với detection + target highlight |

---

## ⏱️ Timing & Performance

```
Frame rate: ~30fps (timer = 30ms)
  
YOLO inference: ~30-50ms (model nhẹ)
  
UART send: mỗi 3 frame = ~90ms
  (để tránh quá tải serial port)
  
FPS display: tính toán real-time, hiển thị góc trên phải
```

---

## 🔄 Frame Processing Flow (Chi Tiết)

```python
# Mỗi 30ms:

cap.read()                    # Đọc frame camera
  ↓
frame_resized = 600×340      # Resize cho YOLO
  ↓
results = YOLO(conf=0.3)     # Inference
  ↓
extract boxes                # Lấy x1,y1,x2,y2,class,conf
  ↓
scale back → orig size       # Scale lại tọa độ
  ↓
tính cx, cy, area            # Tâm & diện tích
  ↓
đếm theo loại                # counts[ripe/unripe/green]
  ↓
vẽ bbox + label              # Tất cả detection
  ↓
lọc candidates (scan mode)   # Chỉ loại cần tìm
  ↓
chọn target (gần tâm nhất)   # best = argmin(distance)
  ↓
vẽ target marker             # Hình vuông dày + dấu
  ↓
build UART frame             # 10-byte frame
  ↓
if _frame_count % 3 == 0:    # Mỗi 3 frame
    send UART                # Gửi tọa độ
  ↓
update UI labels             # Cập nhật thông tin
  ↓
vẽ FPS + mode + counts       # Overlay lên frame
  ↓
convert BGR→RGB              # Để Qt display
  ↓
display QLabel               # Hiển thị
```

---

## 🎯 Key Points

1. **Dynamic Class Mapping**: Không cần hardcode, tự động nhận diện từ model
2. **Center-based Target**: Chọn detection gần **tâm ảnh** nhất, không phải lớn nhất
3. **Scan Modes**: Lọc trước, rồi mới chọn target
4. **Non-blocking Serial**: Thread riêng, UI luôn mềm mượt
5. **Cross-platform**: Hoạt động cả .py lẫn .exe
6. **Real-time FPS**: Hiển thị FPS thực tế, không bị lag

---

## 🛠️ Cách Mở Rộng / Chỉnh Sửa

### Thêm class mới:
```python
KEYWORD_MAP = [
    # Thêm dòng này:
    ("overripe", (20, 20, 200), "#c0392b", "Quá chín", 4),
    ...
]
# Ứng dụng sẽ tự động nhận diện!
```

### Đổi confidence threshold:
```python
results = self.model(frame_resized, conf=0.5, verbose=False)  # Từ 0.3 → 0.5
```

### Đổi tần suất gửi UART:
```python
if self._frame_count % 5 == 0:  # Từ 3 frame → 5 frame (~150ms)
    self._send_uart(uart_bytes)
```

### Đổi target selection (từ gần tâm → lớn nhất):
```python
# Thay dòng này:
best = min(candidates, key=lambda b: (b[7] - img_cx) ** 2 + (b[8] - img_cy) ** 2)
# Bằng dòng này:
best = max(candidates, key=lambda b: b[6])  # b[6] = area
```

---

## 📝 Tóm Tắt Luồng Dữ Liệu

```
Camera Input (720×480)
       ↓
Resize 600×340
       ↓
YOLO v8 (conf=0.3)
       ↓
Extract Boxes → Scale Back
       ↓
Count + Filter by Scan Mode
       ↓
Select Target (nearest to center)
       ↓
Build UART Frame (10 bytes)
       ↓
Send to Robot (mỗi 3 frame)
       ↓
Update UI + Display
       ↓
QLabel Display (RGB frame)
```

---

**Lưu ý**: Chương trình hoàn toàn tự động, không cần tuning thủ công cho các model khác nhau. Chỉ cần cập nhật `KEYWORD_MAP` nếu có class mới! 🎉
