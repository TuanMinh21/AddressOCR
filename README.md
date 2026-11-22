# 📍 Storefront AddressOCR - Hệ thống Trích xuất Địa chỉ Biển hiệu Tiếng Việt

Dự án chuyên sâu về thị giác máy tính và nhận dạng ký tự quang học (OCR) nhằm **định vị chính xác và trích xuất thông tin địa chỉ từ ảnh chụp bảng hiệu, biển quảng cáo cửa hàng tại Việt Nam**.

---

## 🏗️ Kiến trúc Pipeline 2-Stage

Dự án sử dụng kiến trúc phân tách 2 giai đoạn (Two-Stage Pipeline) tối ưu cho biển hiệu phức tạp:

```text
[Ảnh Biển Hiệu]
       │
       ▼
 ┌───────────┐
 │  STAGE 1  │  Bounding Box Detector
 │ (Detector)│  (YOLO26 / YOLOv8 / Faster R-CNN)
 └─────┬─────┘
       │  (Vị trí hộp địa chỉ [x1, y1, x2, y2])
       ▼
 ┌───────────┐
 │  STAGE 2  │  Vietnamese Text Recognizer
 │   (OCR)   │  (PaddleOCR Tiếng Việt / VietOCR Transformer)
 └─────┬─────┘
       │
       ▼
[Chuỗi Địa Chỉ Tiếng Việt Hoàn Chỉnh]
```

* **Giai đoạn 1 (Detector)**: Lọc bỏ toàn bộ chữ gây nhiễu (tên thương hiệu, danh mục sản phẩm, số điện thoại) để bắt trúng banner địa chỉ.
  * **YOLO (YOLO26 / YOLOv8)**: Single-stage detector cực nhanh (~5–15ms), cơ chế NMS-Free (YOLO26) chống trùng lặp hộp.
  * **Faster R-CNN (MobileNetV3)**: Two-stage detector sử dụng RoIAlign giúp căn chỉnh viền hộp sắc nét.
* **Giai đoạn 2 (OCR Engine)**: Nhận diện ký tự tiếng Việt đầy đủ thanh dấu trên vùng ảnh đã crop:
  * **PaddleOCR**: Nhận diện scene-text thực địa biển hiệu ngoài trời rất mạnh mẽ.
  * **VietOCR (VGG Transformer)**: Fine-tuned cho font chữ đậm, chữ nổi, drop-shadow trên biển hiệu.

---

## 📁 Cấu trúc Thư mục Dự án

```text
AddressOCR/
├── application/                # Ứng dụng Web UI Local
│   ├── server.py              # Local Web Server đa luồng (HTTP API)
│   ├── run.sh                 # Script tiện ích 1-click khởi chạy UI
│   └── static/                # Giao diện web (HTML, CSS, JS)
│       ├── index.html
│       ├── css/style.css
│       └── js/app.js
├── data/
│   ├── images/
│   │   ├── train/             # 102 ảnh huấn luyện
│   │   └── val/               # 22 ảnh đánh giá kiểm thử
│   ├── labels/
│   │   ├── train/             # Nhãn bounding box dạng YOLO (class xc yc w h)
│   │   └── val/
│   └── synthetic_ocr/         # Dữ liệu phục vụ fine-tune VietOCR
├── weights/                   # Nơi chứa các file trọng số mô hình
│   ├── best_yolo26n.pt        # Trọng số YOLO26 nano
│   ├── best_yolov8n.pt        # Trọng số YOLOv8 nano
│   ├── best_faster_rcnn_mobilenet.pth # Trọng số Faster R-CNN MobileNetV3
│   └── vietocr_signboard.pth  # Trọng số VietOCR đã fine-tune
├── pipeline.py                # Pipeline suy luận cốt lõi kết hợp Detector + OCR
├── train_yolo.py              # Script huấn luyện riêng cho YOLO (YOLO26, v8, 11)
├── train_faster_rcnn.py       # Script huấn luyện riêng cho Faster R-CNN
├── train_ocr.py               # Script fine-tuning VietOCR
└── data.yaml                  # File cấu hình dataset cho YOLO
```

---

## ⚙️ Cài đặt Môi trường

Khuyến nghị sử dụng môi trường Conda / Miniforge:

```bash
# Kích hoạt môi trường
conda activate AddressOCR

# Cài đặt các thư viện phụ thuộc chính
pip install ultralytics torch torchvision opencv-python pillow vietocr paddlepaddle paddleocr
```

---

## 🚀 1. Khởi chạy Ứng dụng Web UI Local (`/application`)

Ứng dụng cung cấp giao diện tương tác trực quan: chọn mô hình, chọn OCR engine, tinh chỉnh threshold, kéo thả ảnh hoặc test 1-chạm từ bộ ảnh mẫu.

### Khởi động Server:
```bash
# Cách 1: Chạy bằng script tiện ích
./application/run.sh

# Cách 2: Chạy trực tiếp qua Python
python application/server.py --host localhost --port 8000
```

Mở trình duyệt web và truy cập:
👉 **`http://localhost:8000`**

### Các tính năng trên giao diện:
* **Chọn Model**: Tùy chọn linh hoạt YOLO26n, YOLOv8n, Faster R-CNN MobileNetV3.
* **Chọn OCR Engine**: Chuyển đổi giữa PaddleOCR và VietOCR.
* **Thanh trượt Thresholds**: Tinh chỉnh `Confidence` (ngưỡng tự tin) và `Padding` (mở rộng lề crop).
* **Test nhanh**: Bấm chọn các ảnh mẫu (`img96.png`, `img92.jpg`, `img100.png`,...) để xem kết quả ngay lập tức.
* **Hiển thị trực quan**: Xem ảnh bounding box, thời gian suy luận (latency ms) và nút `📋 Sao chép` địa chỉ.

---

## 💻 2. Chạy Pipeline qua Dòng lệnh (CLI Inference)

File [pipeline.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/pipeline.py) hỗ trợ chạy suy luận linh hoạt với mọi mô hình và OCR engine.

### Cú pháp tổng quát:
```bash
python pipeline.py <input_image_path> --weights <weights_path> --ocr <paddle|vietocr> --visualize <output_image_path>.jpg
```

### Các ví dụ cụ thể:

* **Chạy với YOLO (YOLO26 / YOLOv8) và PaddleOCR (Khuyên dùng)**:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_yolo26n.pt --ocr paddle --visualize <output_image_path>.jpg
  ```

* **Chạy với YOLO và VietOCR**:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_yolo26n.pt --ocr vietocr --visualize <output_image_path>.jpg
  ```

* **Chạy với Faster R-CNN (MobileNetV3)**:
  Pipeline tự động nhận diện file trọng số `.pth`:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_faster_rcnn_mobilenet.pth --ocr paddle --visualize <output_image_path>.jpg
  ```

> **Gợi ý kiểm thử nhanh**: Bạn có thể thay `<input_image_path>` bằng bất kỳ ảnh nào trong thư mục `data/images/val/` (ví dụ: `data/images/val/img96.png`), và `<output_image_path>.jpg` bằng tên file kết quả mong muốn (ví dụ: `output_result.jpg`).

### Các tham số CLI chính trong `pipeline.py`:
| Tham số | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `image` | *(Bắt buộc)* | Đường dẫn file ảnh đầu vào |
| `--weights` | `weights/best.pt` | Đường dẫn trọng số (`.pt` cho YOLO, `.pth` cho Faster R-CNN) |
| `--ocr` | `paddle` | Bộ giải mã chữ (`paddle`, `vietocr`, hoặc `transformer`) |
| `--conf` | `0.35` | Ngưỡng tự tin phát hiện bounding box |
| `--padding` | `4` | Số pixel mở rộng lề hộp để tránh mất nét chữ mép viền |
| `--visualize` | `None` | Đường dẫn lưu ảnh trực quan hóa bounding box |

---

## 🎯 3. Hướng dẫn Huấn luyện Mô hình (Model Training)

### A. Huấn luyện YOLO (`train_yolo.py`)
File [train_yolo.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_yolo.py) tối ưu riêng cho việc train các mô hình họ YOLO (YOLO26, YOLOv8, YOLO11):

**Cú pháp tổng quát:**
```bash
python train_yolo.py --model <model_name>.pt --epochs <num_epochs> --batch <batch_size> --imgsz 640
```

**Các ví dụ phổ biến:**
```bash
# 1. Huấn luyện YOLO26 nano (NMS-Free Dual-Head)
python train_yolo.py --model yolo26n.pt --epochs 80 --batch 16 --imgsz 640

# 2. Huấn luyện YOLOv8 nano
python train_yolo.py --model yolov8n.pt --epochs 80 --batch 16 --imgsz 640

# 3. Huấn luyện YOLO26 small (chính xác hơn, cần GPU mạnh hơn)
python train_yolo.py --model yolo26s.pt --epochs 80 --batch 8 --imgsz 640
```
*Trọng số tốt nhất được tự động lưu vào `weights/best_<model_name>.pt` (ví dụ: `weights/best_yolo26n.pt`).*

---

### B. Huấn luyện Faster R-CNN (`train_faster_rcnn.py`)
File [train_faster_rcnn.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_faster_rcnn.py) hỗ trợ huấn luyện Faster R-CNN với backbone **MobileNetV3-Large FPN** (nhẹ, nhanh và phù hợp với quy mô tập dữ liệu):

```bash
python train_faster_rcnn.py --backbone mobilenet --epochs 40 --batch 8 --lr 0.005
```
*Trọng số tốt nhất được tự động lưu tại `weights/best_faster_rcnn_mobilenet.pth` và log quá trình tại `runs/detect/`.*

---

### C. Fine-tune VietOCR cho Biển hiệu (`train_ocr.py`)
Để tăng khả năng nhận diện các kiểu chữ nghệ thuật, chữ 3D nổi trên biển quảng cáo:

```bash
python train_ocr.py --iters 5000 --batch-size 16 --base-model vgg_transformer --export-path weights/vietocr_signboard.pth
```
*Trọng số sau fine-tune được xuất tại `weights/vietocr_signboard.pth` và được `pipeline.py` tự động ưu tiên nạp khi chọn `--ocr vietocr`.*

---

## 📊 So sánh Thực nghiệm: YOLO vs Faster R-CNN

| Tiêu chí | YOLO (YOLO26 / YOLOv8) | Faster R-CNN (MobileNetV3-Large) |
| :--- | :--- | :--- |
| **Kiến trúc** | Single-stage Detector (Grid-based) | Two-stage Detector (RPN + RoIAlign) |
| **Tốc độ suy luận** | Rất nhanh (~5–15 ms) | Khá nhanh (~20–25 ms) |
| **Kích thước file weights**| Cực nhẹ (~5–6 MB) | Vừa phải (~74 MB) |
| **Ưu thế nổi bật** | Tốc độ cao, nắm bắt ngữ cảnh toàn cục tốt trên ảnh nhỏ | RoIAlign căn mép hộp chuẩn xác trên ảnh độ phân giải cao |
| **Khuyến nghị sử dụng** | **Sản phẩm thực tế, chạy hàng ngày** | **Thực nghiệm đối chiếu Two-stage** |

---

## 📝 Giấy phép (License)
Dự án phục vụ mục đích nghiên cứu, học tập và phát triển ứng dụng nhận dạng văn bản tiếng Việt.
