# 📍 Storefront AddressOCR: A Two-Stage Framework for Vietnamese Address Detection and Recognition on Commercial Signboards

An end-to-end computer vision and optical character recognition (OCR) framework engineered to **localize and recognize Vietnamese address sequences from complex, unconstrained commercial storefront signboards**.

---

## 🏗️ Architecture Overview

Extracting address information from Vietnamese commercial signboards presents distinct challenges: prominent 3D brand typography, variable outdoor lighting, high aspect-ratio text banners ($w/h > 10:1$), and multi-stacked Vietnamese diacritics. To address these challenges, this project adopts a decoupled **Two-Stage Pipeline**:

```text
       [Input Storefront Image]
                  │
                  ▼
       ┌─────────────────────┐
       │       STAGE 1       │   Targeted Region Localization
       │ (Bounding Box Det.) │   (YOLO26 / YOLOv8 / Faster R-CNN)
       └──────────┬──────────┘
                  │  Coordinates [x1, y1, x2, y2] + Margin Padding
                  ▼
       ┌─────────────────────┐
       │       STAGE 2       │   Vietnamese Text Recognition & Regex Cleanup
       │   (Scene-Text OCR)  │   (Fine-tuned VietOCR / PaddleOCR / TrOCR)
       └──────────┬──────────┘
                  │
                  ▼
   [Normalized Vietnamese Address String]
```

### 1. Stage 1: Address Region Detection (Localization)
Isolates the target address banner while filtering out high-saliency distractor elements (brand names, product catalogs, telephone numbers, and promotional slogans).
* **Single-Stage Detectors (YOLO26 / YOLOv8 / YOLO11)**:
  * Optimized for real-time inference (~10–15 ms latency).
  * **YOLO26** features an end-to-end NMS-free dual-head design using Task-Aligned One-to-One matching, eliminating non-maximum suppression latency and preventing box-splitting on long horizontal banners.
* **Two-Stage Detectors (Faster R-CNN MobileNetV3-Large FPN)**:
  * Utilizes Region Proposal Networks (RPN) paired with **RoIAlign** for sub-pixel feature map sampling and an aspect-ratio geometric filter ($w/h \ge 2.5$).

### 2. Stage 2: Vietnamese Scene-Text Recognition (OCR)
Crops the localized address region directly from the full-resolution source image (with configurable border padding) and performs sequence recognition:
* **VietOCR (VGG-Transformer)**: Fine-tuned on synthetic Vietnamese signboard text lines featuring condensed typefaces, uppercase diacritics, embossed 3D lettering, and drop-shadows (`weights/vietocr_signboard.pth`). Recommended for maximum Vietnamese diacritic accuracy.
* **PaddleOCR (Scene-Text CTC/SVTR Model)**: Robust against multi-line crops, uneven outdoor illumination, and partial edge occlusions, with automatic $2\times$ bicubic upscaling for low-height crops ($h < 60\text{ px}$) and document orientation flipping disabled (`use_doc_orientation_classify=False`).
* **TrOCR (Optional Hugging Face VisionEncoderDecoder)**: Configurable Transformer OCR backend (`--ocr transformer`).

---

## 📁 Repository Structure

```text
AddressOCR/
├── application/                # Interactive Local Web Application
│   ├── server.py              # Multi-threaded HTTP REST API server (localhost:8000)
│   ├── run.sh                 # Single-command launcher script
│   └── static/                # Modern Web UI assets (HTML5, CSS3, ES6 JS)
│       ├── index.html
│       ├── css/style.css
│       └── js/app.js
├── data/
│   ├── images/
│   │   ├── train/             # Training partition (102 storefront images)
│   │   ├── val/               # Validation partition (22 storefront images)
│   │   └── test/              # Unlabeled in-the-wild test samples
│   ├── labels/
│   │   ├── train/             # YOLO-format bounding box annotations (class xc yc w h)
│   │   └── val/
│   └── synthetic_ocr/         # Synthetic signboard text corpus for VietOCR fine-tuning
├── tools/
│   ├── generate_synthetic_signs.py # Synthetic signboard line generator for OCR fine-tuning
│   ├── evaluate_benchmark.py       # Automated Detection & End-to-End (NED) benchmark suite
│   ├── imgs_to_labels.py           # Annotation extractor with OpenCV Inpainting cleanup
│   └── verify_labels.py            # Bounding box annotation verification utility
├── weights/                   # Model checkpoints and serialized weights
│   ├── best_yolov26n.pt       # Fine-tuned YOLO26 Nano checkpoint (alias: best_yolo26n.pt)
│   ├── best_yolov8n.pt        # Fine-tuned YOLOv8 Nano checkpoint
│   ├── best_faster_rcnn_mobilenet.pth # Faster R-CNN MobileNetV3-Large checkpoint
│   ├── best.pt                # Default YOLO checkpoint fallback
│   └── vietocr_signboard.pth  # Fine-tuned VietOCR VGG-Transformer weights
├── pipeline.py                # Unified two-stage inference orchestration engine
├── train_yolo.py              # Dedicated training script for YOLO architectures
├── train_faster_rcnn.py       # Dedicated training script for Faster R-CNN
├── train_ocr.py               # Fine-tuning script for VietOCR on synthetic signboards
├── val_yolo.py                # YOLO validation script (PR/F1 curves & confusion matrix)
├── prepare_dataset.py         # Train/validation dataset splitting utility
├── requirements.txt           # Python package dependencies
└── data.yaml                  # Dataset configuration metadata for Ultralytics
```

---

## ⚙️ Environment Setup & Installation

We recommend creating an isolated Conda or Miniforge virtual environment running **Python 3.10 or 3.11**:

```bash
# 1. Create and activate the virtual environment
conda create -n AddressOCR python=3.11 -y
conda activate AddressOCR

# 2. Install all required dependencies
pip install -r requirements.txt
```

> **Hardware Acceleration Note**: All training, evaluation, and inference scripts automatically detect and utilize the optimal compute backend in the order: **Apple Silicon Metal (`mps`)** → **NVIDIA GPU (`cuda`)** → **CPU (`cpu`)**.
>
> **First-Run Cache Note**: On first execution, `PaddleOCR` and `VietOCR` download their base recognition backbones to your user cache directory (`~/.paddlex/` and `~/.cache/`), which requires an active internet connection once.

---

## 🚀 1. Interactive Web Application (`/application`)

An interactive web dashboard designed for real-time model evaluation, visual inspection, and comparative error analysis.

### Launching the Server:
```bash
# Option A: Via helper launcher script
chmod +x application/run.sh
./application/run.sh

# Option B: Via Python CLI
python application/server.py --host localhost --port 8000
```

Open the interface in any modern web browser:
👉 **`http://localhost:8000`**

### Key Capabilities:
* **Dynamic Model Switching**: Switch seamlessly among YOLO26n, YOLOv8n, and Faster R-CNN MobileNetV3-Large checkpoints.
* **OCR Engine Selection**: Toggle between `PaddleOCR` and fine-tuned `VietOCR`.
* **Hyperparameter Controls**: Real-time sliders for detection confidence threshold ($0.10 - 0.90$) and crop margin padding ($0 - 16\text{ px}$).
* **Sample Gallery & Custom Uploads**: Evaluate validation samples with one click or upload arbitrary storefront images.
* **In-Memory Model Caching**: Thread-safe extractor caching keeps subsequent inference latency minimal.

---

## 💻 2. Command-Line Inference (`pipeline.py`)

The unified CLI engine [pipeline.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/pipeline.py) supports both `.pt` (YOLO) and `.pth` (Faster R-CNN) checkpoints alongside multiple OCR backends.

### General Syntax:
```bash
python pipeline.py <input_image_path> --weights <weights_path> --ocr <paddle|vietocr|transformer> --visualize <output_file_name>.jpg
```

### Examples:

* **YOLO26n + Fine-Tuned VietOCR (Highest End-to-End Vietnamese Diacritic Accuracy)**:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_yolov26n.pt --ocr vietocr --visualize <output_file_name>.jpg
  ```

* **YOLO26n + PaddleOCR (Robust on Multi-Line or Partially Cropped Signboards)**:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_yolov26n.pt --ocr paddle --visualize <output_file_name>.jpg
  ```

* **Faster R-CNN (MobileNetV3-Large FPN) + VietOCR / PaddleOCR**:
  The pipeline automatically detects `.pth` Faster R-CNN checkpoints:
  ```bash
  python pipeline.py <input_image_path> --weights weights/best_faster_rcnn_mobilenet.pth --ocr vietocr --visualize <output_file_name>.jpg
  ```

> **Note on Checkpoint Naming**: `pipeline.py` automatically resolves `weights/best_yolo26n.pt` and `weights/best_yolov26n.pt` interchangeably, so both pre-existing and newly trained YOLO26n checkpoints work out of the box.

### CLI Parameter Reference:
| Parameter | Default | Description |
| :--- | :--- | :--- |
| `image` | *(Required)* | Filepath to the input storefront image |
| `--weights` | `weights/best.pt` | Path to Stage-1 detector checkpoint (`.pt` for YOLO, `.pth` for Faster R-CNN) |
| `--ocr` | `paddle` | Stage-2 recognition backend (`paddle`, `vietocr`, or `transformer`) |
| `--conf` | `0.35` | Confidence threshold for candidate bounding box filtering |
| `--padding` | `4` | Pixel margin added around localized bounding boxes on the original image |
| `--visualize` | `None` | Optional destination path (e.g., `<output_file_name>.jpg`) to save annotated image |
| `--font-size` | `None` | Optional overlay label font size in pixels (auto-scaled if omitted) |
| `--transformer-model` | `microsoft/trocr-small-printed` | Hugging Face model ID or local path when `--ocr transformer` is selected |

---

## 🗂️ 3. Dataset Preparation & Synthetic Corpus Generation

### A. Splitting Custom Detection Data (`prepare_dataset.py`)
If you add new raw images and YOLO `.txt` label files, split them into `data/images/{train,val}` and `data/labels/{train,val}`:
```bash
python prepare_dataset.py --images <raw_images_dir> --labels <raw_labels_dir> --val-ratio 0.2
```

### B. Generating Synthetic Signboard Lines for OCR (`tools/generate_synthetic_signs.py`)
Before fine-tuning VietOCR from scratch, generate (or refresh) the synthetic Vietnamese signboard text dataset (featuring condensed fonts, 3D drop-shadows, high-contrast color schemes, and slat backgrounds):
```bash
python tools/generate_synthetic_signs.py --train-count 5000 --val-count 500 --out-dir data/synthetic_ocr
```

---

## 🎯 4. Model Training & Fine-Tuning

### A. YOLO Address Detector Training (`train_yolo.py`)
[train_yolo.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_yolo.py) trains single-stage Ultralytics YOLO models (supporting `YOLO26`, `YOLOv8`, and `YOLO11` shorthand aliases or `.pt` weights):

**General Syntax:**
```bash
python train_yolo.py --model <model_name_or_alias> --epochs <num_epochs> --batch <batch_size> --imgsz 640
```

**Common Examples:**
```bash
# 1. Train YOLO26 Nano (NMS-Free Dual-Head Architecture) -> saves weights/best_yolo26n.pt
python train_yolo.py --model yolo26n.pt --epochs 80 --batch 16 --imgsz 640

# 2. Train YOLOv8 Nano -> saves weights/best_yolov8n.pt
python train_yolo.py --model yolov8n.pt --epochs 80 --batch 16 --imgsz 640

# 3. Train YOLO26 Nano and also update weights/best.pt as the default pipeline checkpoint
python train_yolo.py --model yolo26n --epochs 80 --batch 16 --update-default
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `--model` | `yolo26n.pt` | Base checkpoint or shorthand alias (`yolo26n`, `yolo26s`, `yolov8n`, `yolo11n`, etc.) |
| `--data` | `data.yaml` | Path to Ultralytics dataset YAML configuration |
| `--epochs` | `80` | Number of training epochs |
| `--batch` | `16` | Training batch size |
| `--imgsz` | `640` | Input image resolution during training |
| `--name` | `address_<model>` | Run folder name under `runs/detect/` |
| `--weights-out` | `weights/best_<model>.pt` | Export destination for the best checkpoint |
| `--update-default` | `False` | Copy the best checkpoint to `weights/best.pt` upon completion |

---

### B. Faster R-CNN Detector Training (`train_faster_rcnn.py`)
[train_faster_rcnn.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_faster_rcnn.py) trains a two-stage Faster R-CNN detector with a **MobileNetV3-Large FPN** backbone, cosine annealing learning rate scheduler, and per-epoch mAP@0.50 validation:

```bash
# Train with SGD (default) -> saves weights/best_faster_rcnn_mobilenet.pth
python train_faster_rcnn.py --backbone mobilenet --epochs 40 --batch 8 --optimizer sgd --lr 0.005 --imgsz 1024

# Train with AdamW optimizer
python train_faster_rcnn.py --backbone mobilenet --epochs 40 --batch 8 --optimizer adamw --lr 0.0001 --imgsz 1024
```

---

### C. VietOCR Signboard Fine-Tuning (`train_ocr.py`)
[train_ocr.py](file:///Users/minhle/Projects/ImageProcessing/AddressOCR/train_ocr.py) fine-tunes VietOCR (`vgg_transformer` or `vgg_seq2seq`) on `data/synthetic_ocr/` (including built-in NumPy 2.x compatibility patches and macOS MPS DataLoader settings):

```bash
python train_ocr.py \
  --data-root data/synthetic_ocr \
  --iters 5000 \
  --batch-size 16 \
  --base-model vgg_transformer \
  --export-path weights/vietocr_signboard.pth
```
*When `weights/vietocr_signboard.pth` is present, `pipeline.py --ocr vietocr` loads it automatically.*

---

## 📈 5. Validation & End-to-End Evaluation

### A. Stage-1 YOLO Validation Plots (`val_yolo.py`)
Exports Precision, Recall, mAP@50, mAP@50-95, F1/PR curves, confusion matrices, and prediction mosaics to `runs/detect/<run_name>/`:
```bash
python val_yolo.py --weights weights/best_yolov26n.pt --data data.yaml --conf 0.25 --iou 0.60 --name val_eval
```

### B. Full Comparative Benchmark (`tools/evaluate_benchmark.py`)
Evaluates all detector architectures (YOLO26n, YOLOv8n, Faster R-CNN MobileNetV3-Large) paired with both OCR backends (PaddleOCR and VietOCR) on the validation split, reporting both **Address Detection** (`Precision`, `Recall`, `F-score` at $\text{IoU} \ge 0.50$) and **End-to-End Spotting** (`Precision`, `Recall`, `F-score`, and `Avg. ED` at $\text{IoU} \ge 0.50, \text{NED} \le 0.45$):
```bash
python tools/evaluate_benchmark.py
```

---

## 📊 Comparative Analysis: Detector & OCR Trade-Offs

| Component | Model | Key Strengths | Practical Trade-Offs |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **YOLO26n** | Highest detection F1 (`0.79`) & Recall (`0.95`); NMS-Free One-to-One matching prevents box-splitting on long banners; ultra-light (`5.4 MB`, `~11 ms`). | Slight horizontal edge tightness on ultra-wide lines (mitigated via `--padding 4`). |
| **Stage 1** | **Faster R-CNN (MobileNetV3)** | Tight RoIAlign boundaries and high confidence on high-resolution storefronts (`F1 = 0.74`). | Larger footprint (`74 MB`, `~25 ms`); local RPN proposal competition on small cluttered images. |
| **Stage 1** | **YOLOv8n** | Fast inference (`~10 ms`, `6.6 MB`) and rapid convergence on small datasets. | Susceptible to box-splitting on extreme aspect-ratio banners ($w/h > 10:1$). |
| **Stage 2** | **VietOCR (Fine-Tuned)** | Best End-to-End F1 (`0.75`) and lowest `Avg. ED` (`0.23`); preserves stacked Vietnamese diacritics accurately. | Designed for single-line crops; autoregressive decoder may hallucinate if leading tokens are severely blurred/tilted. |
| **Stage 2** | **PaddleOCR** | CTC decoding stays grounded to visual character strokes without hallucination; handles multi-line boxes. | Shared Latin vocabulary frequently drops diacritics on ALL-CAPS Vietnamese text. |

---

## 📝 License & Academic Attribution
This project is released for academic, research, and educational purposes. When utilizing or extending this codebase, please cite the corresponding repository.
