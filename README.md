# 📍 Storefront AddressOCR: A Two-Stage Framework for Vietnamese Address Detection and Recognition on Commercial Signboards

An end-to-end computer vision and optical character recognition (OCR) framework engineered to **localize and recognize Vietnamese address sequences from complex, unconstrained commercial storefront signboards**.

---

## 🏗️ Architecture Overview

Extracting address information from Vietnamese commercial signboards presents distinct challenges: prominent brand typography, variable lighting, high aspect-ratio text blocks, and complex diacritic combinations. To address these challenges, this project adopts a decoupled **Two-Stage Pipeline**:

```text
       [Input Storefront Image]
                  │
                  ▼
       ┌─────────────────────┐
       │       STAGE 1       │   Targeted Region Localization
       │ (Bounding Box Det.) │   (YOLO26 / YOLOv8 / Faster R-CNN)
       └──────────┬──────────┘
                  │  Coordinates [x1, y1, x2, y2]
                  ▼
       ┌─────────────────────┐
       │       STAGE 2       │   Vietnamese Text Recognition
       │   (Scene-Text OCR)  │   (PaddleOCR / Fine-tuned VietOCR)
       └──────────┬──────────┘
                  │
                  ▼
   [Extracted Vietnamese Address String]
```

### 1. Stage 1: Address Region Detection (Localization)
Isolates the target address banner while filtering out high-saliency distractor elements (brand names, product catalogs, telephone numbers, and promotional slogans).
* **Single-Stage Detectors (YOLO26 / YOLOv8)**:
  * Optimized for real-time inference (~5–15 ms latency).
  * **YOLO26** features an end-to-end NMS-free dual-head design using Task-Aligned One-to-One matching, eliminating non-maximum suppression latency and preventing duplicate box hallucinations.
* **Two-Stage Detectors (Faster R-CNN MobileNetV3-Large FPN)**:
  * Utilizes Region Proposal Networks (RPN) paired with **RoIAlign** for feature map sampling.
  * Preserves spatial resolution without quantization loss, ensuring accurate boundary localization for long, continuous text banners.

### 2. Stage 2: Vietnamese Scene-Text Recognition (OCR)
Performs sequence recognition on the cropped, aspect-ratio-corrected address proposals.
* **PaddleOCR (Vietnamese Scene-Text Model)**: Highly robust against outdoor scene-text variations, uneven illumination, and perspective distortions.
* **VietOCR (VGG-Transformer)**: Fine-tuned on synthetic and in-the-wild signboard datasets featuring condensed fonts, embossed 3D lettering, and drop-shadows.

---

## 📁 Repository Structure

```text
AddressOCR/
├── application/                # Interactive Local Web Application
│   ├── server.py              # Multi-threaded HTTP REST API server
│   ├── run.sh                 # Single-command launcher script
│   └── static/                # Modern Web UI assets (HTML5, CSS3, ES6 JS)
│       ├── index.html
│       ├── css/style.css
│       └── js/app.js
├── data/
│   ├── images/
│   │   ├── train/             # Training partition (102 images)
│   │   └── val/               # Validation partition (22 images)
│   ├── labels/
│   │   ├── train/             # YOLO-format bounding box annotations (class xc yc w h)
│   │   └── val/
│   └── synthetic_ocr/         # Synthetic corpus for VietOCR fine-tuning
├── weights/                   # Model checkpoints and serialized weights
│   ├── best_yolo26n.pt        # YOLO26 Nano checkpoint
│   ├── best_yolov8n.pt        # YOLOv8 Nano checkpoint
│   ├── best_faster_rcnn_mobilenet.pth # Faster R-CNN MobileNetV3 checkpoint
│   └── vietocr_signboard.pth  # Fine-tuned VietOCR VGG-Transformer weights
├── pipeline.py                # Unified two-stage inference orchestration engine
├── train_yolo.py              # Dedicated training script for YOLO architectures
├── train_faster_rcnn.py       # Dedicated training script for Faster R-CNN
├── train_ocr.py               # Fine-tuning routine for VietOCR
└── data.yaml                  # Dataset configuration metadata for Ultralytics
```

---

## ⚙️ Environment Setup & Installation

We recommend using a dedicated Conda or Miniforge virtual environment with Python 3.10+:

```bash
# Activate environment
conda activate AddressOCR

# Install core dependencies
pip install ultralytics torch torchvision opencv-python pillow vietocr paddlepaddle paddleocr
```

---

## 🚀 1. Interactive Web Application (`/application`)

An interactive dashboard designed for real-time model evaluation, visual inspection, and comparative error analysis.

### Launching the Server:
```bash
# Option A: Via helper script
./application/run.sh

# Option B: Via Python CLI
python application/server.py --host localhost --port 8000
```

Access the user interface via any modern web browser:
👉 **`http://localhost:8000`**

### Key Features:
* **Dynamic Model Switching**: Select among pre-trained YOLO26n, YOLOv8n, and Faster R-CNN MobileNetV3 models.
* **OCR Engine Selection**: Toggle between PaddleOCR and VietOCR.
* **Hyperparameter Controls**: Real-time sliders for detection confidence threshold ($0.10 - 0.90$) and crop margin padding ($0 - 16\text{ px}$).
* **One-Click Sample Gallery**: Directly evaluate benchmark samples (`img96.png`, `img92.jpg`, etc.) from the validation dataset.
* **Comparative Visualizer**: Side-by-side inspection of raw input versus annotated output with overlaid bounding boxes and confidence metrics.
* **In-Memory Model Caching**: Extractor instances are cached in memory to ensure sub-50ms subsequent inference runs.

---

## 💻 2. Command-Line Inference (`pipeline.py`)

The unified CLI inference engine supports all detector variants and recognition backends:

### General Syntax:
```bash
python pipeline.py <input_image_path> --weights <weights_path> --ocr <paddle|vietocr> --visualize <output_image_path>.jpg
```

### Examples:

* **Inference using YOLO (YOLO26 / YOLOv8) and PaddleOCR (Recommended)**:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_yolo26n.pt --ocr paddle --visualize <output_image_path>.jpg
  ```

* **Inference using YOLO and VietOCR**:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_yolo26n.pt --ocr vietocr --visualize <output_image_path>.jpg
  ```

* **Inference using Faster R-CNN (MobileNetV3-Large)**:
  The pipeline dynamically detects PyTorch checkpoint formats (`.pth`):
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_faster_rcnn_mobilenet.pth --ocr paddle --visualize <output_image_path>.jpg
  ```

> **Evaluation Tip**: You can substitute `<input_image_path>` with any image from `data/images/val/` (e.g., `data/images/val/img96.png`), and `<output_image_path>.jpg` with your desired target path (e.g., `output_result.jpg`).

### CLI Parameter Reference:
| Parameter | Default | Description |
| :--- | :--- | :--- |
| `image` | *(Required)* | Filepath to the target storefront image |
| `--weights` | `weights/best.pt` | Path to detection model checkpoint (`.pt` for YOLO, `.pth` for Faster R-CNN) |
| `--ocr` | `paddle` | Recognition backend (`paddle`, `vietocr`, or `transformer`) |
| `--conf` | `0.35` | Confidence threshold for candidate proposal filtering |
| `--padding` | `4` | Pixel padding applied around localized bounding boxes to preserve border diacritics |
| `--visualize` | `None` | Optional destination path to render the annotated visual output |

---

## 🎯 3. Model Training & Fine-Tuning

### A. YOLO Training (`train_yolo.py`)
File [train_yolo.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_yolo.py) is dedicated to single-stage YOLO model optimization (supporting YOLO26, YOLOv8, and YOLO11):

**General Syntax:**
```bash
python train_yolo.py --model <model_name>.pt --epochs <num_epochs> --batch <batch_size> --imgsz 640
```

**Common Examples:**
```bash
# 1. Train YOLO26 Nano (NMS-Free Dual-Head Architecture)
python train_yolo.py --model yolo26n.pt --epochs 80 --batch 16 --imgsz 640

# 2. Train YOLOv8 Nano
python train_yolo.py --model yolov8n.pt --epochs 80 --batch 16 --imgsz 640

# 3. Train YOLO26 Small (Higher capacity for dense signage)
python train_yolo.py --model yolo26s.pt --epochs 80 --batch 8 --imgsz 640
```
*Best model weights are automatically serialized to `weights/best_<model_name>.pt`.*

---

### B. Faster R-CNN Training (`train_faster_rcnn.py`)
File [train_faster_rcnn.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_faster_rcnn.py) trains a two-stage Faster R-CNN detector with a lightweight **MobileNetV3-Large FPN** backbone:

```bash
python train_faster_rcnn.py --backbone mobilenet --epochs 40 --batch 8 --lr 0.005
```
*Features cosine annealing learning rate scheduling, automated coordinate transformation (normalized YOLO format to absolute pixel space), and validation metrics tracking (mAP@0.50, Precision, Recall). Checkpoints are saved to `weights/best_faster_rcnn_mobilenet.pth`.*

---

### C. VietOCR Fine-Tuning (`train_ocr.py`)
To adapt VietOCR for challenging typographical conditions (condensed typefaces, 3D relief text, slat panel backgrounds):

```bash
python train_ocr.py --iters 5000 --batch-size 16 --base-model vgg_transformer --export-path weights/vietocr_signboard.pth
```
*The resulting checkpoint at `weights/vietocr_signboard.pth` is automatically loaded by `pipeline.py` when `--ocr vietocr` is specified.*

---

## 📊 Comparative Analysis: YOLO vs. Faster R-CNN

| Evaluation Dimension | YOLO (YOLO26 / YOLOv8) | Faster R-CNN (MobileNetV3-Large) |
| :--- | :--- | :--- |
| **Architectural Paradigm** | Single-stage Detector (Grid-based / Anchor-free) | Two-stage Detector (RPN + RoIAlign) |
| **Inference Latency** | Ultra-low (~5–15 ms) | Moderate (~20–25 ms) |
| **Model Parameter Footprint** | Extremely compact (~5–6 MB) | Moderate (~74 MB) |
| **Global Context Encoding** | Superior context integration over low-resolution signboards | Evaluates candidate proposals locally |
| **Boundary Precision** | Strong, though susceptible to aspect-ratio dispersion | RoIAlign provides fine-grained sub-pixel feature pooling |
| **Recommended Deployment** | **Production pipelines, real-time edge devices** | **Structural benchmarking and high-res localization** |

---

## 📝 License & Academic Attribution
This project is released for academic, research, and educational purposes. When utilizing or extending this codebase, please cite the corresponding repository.
