import os
import re
import sys
import argparse
import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

class AddressExtractor:
    """
    Two-stage targeted pipeline:
    1. Custom YOLO detector locates the address bounding box(es), ignoring distractor text.
    2. OCR Engine (PaddleOCR or VietOCR) recognizes Vietnamese diacritics and address text
       from the cropped regions.
    """
    # "weights/best.pt"
    def __init__(
        self,
        yolo_weights_path="weights/best.pt", 
        conf_threshold=0.35,
        ocr_engine="paddle",
        transformer_model="microsoft/trocr-small-printed",
        device=None
    ):
        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.conf_threshold = conf_threshold
        self.yolo_weights_path = yolo_weights_path
        self.ocr_engine = ocr_engine.lower()
        self.transformer_model_name = transformer_model

        # Resolve weights path (seamlessly handle yolo26 <-> yolov26 naming aliases)
        if not os.path.exists(yolo_weights_path):
            alt_path = None
            if "best_yolo26" in yolo_weights_path:
                candidate = yolo_weights_path.replace("best_yolo26", "best_yolov26")
                if os.path.exists(candidate):
                    alt_path = candidate
            elif "best_yolov26" in yolo_weights_path:
                candidate = yolo_weights_path.replace("best_yolov26", "best_yolo26")
                if os.path.exists(candidate):
                    alt_path = candidate

            if alt_path:
                print(f"--> Note: '{yolo_weights_path}' not found; resolved to '{alt_path}'.")
                yolo_weights_path = alt_path
                self.yolo_weights_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Detector weights not found at '{yolo_weights_path}'.\n"
                    "Please train your model using `python train_yolo.py` or `python train_faster_rcnn.py`."
                )

        # Detect model architecture (Faster R-CNN vs YOLO)
        if yolo_weights_path.endswith(".pth") or "faster_rcnn" in yolo_weights_path.lower():
            self.detector_type = "faster_rcnn"
            print(f"Loading Faster R-CNN detector from '{yolo_weights_path}' on {self.device}...")
            from train_faster_rcnn import create_faster_rcnn_model
            checkpoint = torch.load(yolo_weights_path, map_location=self.device, weights_only=False)
            backbone = "mobilenet"
            if isinstance(checkpoint, dict):
                backbone = checkpoint.get("backbone", "mobilenet")
                state_dict = checkpoint.get("model_state_dict", checkpoint)
            else:
                state_dict = checkpoint
            self.detector = create_faster_rcnn_model(backbone=backbone, num_classes=2)
            self.detector.load_state_dict(state_dict)
            self.detector.to(self.device)
            self.detector.eval()
        else:
            self.detector_type = "yolo"
            print(f"Loading YOLO detector from '{yolo_weights_path}' on {self.device}...")
            self.detector = YOLO(yolo_weights_path)

        # Initialize chosen OCR engine
        if self.ocr_engine == "paddle":
            print("Loading PaddleOCR (Vietnamese scene-text model)...")
            from paddleocr import PaddleOCR
            self.paddle_ocr = PaddleOCR(lang="vi", use_doc_orientation_classify=False)
            self.viet_ocr = None
            self.trocr_processor = None
            self.trocr_model = None
        elif self.ocr_engine == "vietocr":
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor
            config = Cfg.load_config_from_name("vgg_transformer")
            config["device"] = self.device
            config["predictor"]["beamsearch"] = False
            custom_weights = "weights/vietocr_signboard.pth"
            if os.path.exists(custom_weights):
                print(f"Loading fine-tuned signboard weights from '{custom_weights}' on {self.device}...")
                config["weights"] = custom_weights
            else:
                print(f"Loading pretrained VietOCR (vgg_transformer) on {self.device}...")
            self.viet_ocr = Predictor(config)
            self.paddle_ocr = None
            self.trocr_processor = None
            self.trocr_model = None
        elif self.ocr_engine == "transformer":
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            print(f"Loading Vision Transformer OCR ('{transformer_model}') on {self.device}...")
            try:
                # Fast local load from cache or local directory if available
                self.trocr_processor = TrOCRProcessor.from_pretrained(transformer_model, local_files_only=True)
                self.trocr_model = VisionEncoderDecoderModel.from_pretrained(transformer_model, local_files_only=True).to(self.device)
            except Exception:
                # Fallback to downloading if not cached locally
                self.trocr_processor = TrOCRProcessor.from_pretrained(transformer_model)
                self.trocr_model = VisionEncoderDecoderModel.from_pretrained(transformer_model).to(self.device)
            self.trocr_model.eval()
            self.paddle_ocr = None
            self.viet_ocr = None
        else:
            raise ValueError(f"Unsupported OCR engine: '{ocr_engine}'. Choose 'paddle', 'vietocr', or 'transformer'.")

    @staticmethod
    def clean_address(text: str) -> str:
        """
        Strips common address prefix labels (e.g. 'Đ/c:', 'ĐC:', 'Địa chỉ:')
        and collapses whitespace without modifying the recognized characters.
        """
        cleaned = text.strip()
        cleaned = re.sub(r"^(đ\/c|đc|địa chỉ|dc|address|add|e:)\s*[:.-]?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip()

    def _ocr_crop(self, crop_bgr: np.ndarray) -> str:
        """
        Runs OCR on a single cropped address region using the active engine.
        """
        h, w = crop_bgr.shape[:2]
        if h == 0 or w == 0:
            return ""

        if self.ocr_engine == "paddle":
            # Upscale 2x if height < 60px for superior scene-text recognition
            if h < 60:
                crop_proc = cv2.resize(crop_bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            else:
                crop_proc = crop_bgr

            if hasattr(self.paddle_ocr, "predict"):
                res = self.paddle_ocr.predict(crop_proc)
            else:
                res = self.paddle_ocr.ocr(crop_proc)
            extracted_lines = []
            if res and len(res) > 0:
                # PaddleOCR 3.7+ (dict format with rec_texts)
                if isinstance(res[0], dict) and "rec_texts" in res[0]:
                    extracted_lines = res[0]["rec_texts"]
                # PaddleOCR legacy format: list of [[box, [text, conf]], ...]
                elif isinstance(res[0], list):
                    for item in res[0]:
                        if len(item) == 2 and isinstance(item[1], (list, tuple)):
                            extracted_lines.append(item[1][0])

            return " ".join(extracted_lines)

        elif self.ocr_engine == "vietocr":
            # VietOCR expects PIL Image RGB
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb)
            return self.viet_ocr.predict(pil_crop)

        elif self.ocr_engine == "transformer":
            # Hugging Face TrOCR / VisionEncoderDecoder expects PIL Image RGB
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb)
            pixel_values = self.trocr_processor(images=pil_crop, return_tensors="pt").pixel_values.to(self.device)
            with torch.no_grad():
                generated_ids = self.trocr_model.generate(pixel_values, max_new_tokens=64)
            return self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def extract(self, image_path: str, padding: int = 4, conf: float = None, min_aspect: float = 2.5) -> dict:
        """
        Runs the 2-stage pipeline:
        - Detects address region(s) with YOLO
        - Filters out non-banner detections (aspect ratio < min_aspect)
        - Crops with margin padding
        - Runs OCR engine (PaddleOCR / VietOCR)
        Returns dict with status, full address, and detected boxes with texts.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at '{image_path}'")

        cv_img = cv2.imread(image_path)
        if cv_img is None:
            raise ValueError(f"Failed to load image from '{image_path}'")
        h_img, w_img = cv_img.shape[:2]
        detection_conf = conf if conf is not None else self.conf_threshold

        # Stage 1: Detect address regions
        raw_boxes = []
        if self.detector_type == "faster_rcnn":
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            import torchvision.transforms.functional as TF
            img_tensor = TF.to_tensor(pil_img).to(self.device)
            with torch.no_grad():
                preds = self.detector([img_tensor])[0]
            boxes = preds["boxes"].cpu().numpy()
            scores = preds["scores"].cpu().numpy()
            labels = preds["labels"].cpu().numpy()
            for b, s, l in zip(boxes, scores, labels):
                if l == 1 and s >= detection_conf:
                    coords = [int(round(v)) for v in b]
                    bw = coords[2] - coords[0]
                    bh = coords[3] - coords[1]
                    if bh > 0 and (bw / bh) >= min_aspect:
                        raw_boxes.append((coords, float(s)))
        else:
            results = self.detector.predict(cv_img, conf=detection_conf, verbose=False)
            for r in results:
                for box in r.boxes:
                    coords = [int(v) for v in box.xyxy[0].tolist()]
                    confidence = float(box.conf[0])
                    bw = coords[2] - coords[0]
                    bh = coords[3] - coords[1]
                    # Filter out square/vertical non-address objects (e.g. side rental posters)
                    if bh > 0 and (bw / bh) >= min_aspect:
                        raw_boxes.append((coords, confidence))

        if not raw_boxes:
            return {
                "status": "not_found",
                "address": "",
                "detections": [],
                "image_size": (w_img, h_img)
            }

        # Sort detections vertically (top to bottom) for multi-line address banners
        raw_boxes.sort(key=lambda b: b[0][1])

        detections = []
        recognized_lines = []

        for coords, confidence in raw_boxes:
            x1, y1, x2, y2 = coords
            crop_x1 = max(0, x1 - padding)
            crop_y1 = max(0, y1 - padding)
            crop_x2 = min(w_img, x2 + padding)
            crop_y2 = min(h_img, y2 + padding)

            crop_bgr = cv_img[crop_y1:crop_y2, crop_x1:crop_x2]

            # Stage 2: OCR
            raw_text = self._ocr_crop(crop_bgr)
            cleaned_text = self.clean_address(raw_text)

            detections.append({
                "box": [crop_x1, crop_y1, crop_x2, crop_y2],
                "confidence": confidence,
                "raw_text": raw_text,
                "cleaned_text": cleaned_text
            })

            if cleaned_text:
                recognized_lines.append(cleaned_text)

        full_address = ", ".join(recognized_lines) if len(recognized_lines) > 1 else (recognized_lines[0] if recognized_lines else "")

        return {
            "status": "success",
            "address": full_address,
            "engine": self.ocr_engine,
            "detections": detections,
            "image_size": (w_img, h_img)
        }

    def visualize(self, image_path: str, result: dict, output_path: str = "result.jpg", font_size: int = None):
        """
        Draws the detected address bounding box and the recognized address on the image.
        Uses a compact, scaled font with background fill for clear readability without clutter.
        """
        img = Image.open(image_path).convert("RGB")
        w_img, h_img = img.size
        draw = ImageDraw.Draw(img)

        # Scale font size appropriately if not specified: compact 11-14px
        if font_size is None:
            font_size = max(11, min(14, int(h_img * 0.04)))

        font = None
        for font_candidate in [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "Arial.ttf"
        ]:
            if os.path.exists(font_candidate):
                try:
                    font = ImageFont.truetype(font_candidate, font_size)
                    break
                except Exception:
                    pass

        if font is None:
            font = ImageFont.load_default()

        for item in result.get("detections", []):
            x1, y1, x2, y2 = item["box"]
            text = item["cleaned_text"]
            conf = item["confidence"]

            # Draw green bounding box for address
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)

            label = f"{text} ({conf:.2f})" if text else f"address ({conf:.2f})"

            # Calculate text size using font.getbbox()
            try:
                bbox = font.getbbox(label)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            except Exception:
                text_w = len(label) * 7
                text_h = font_size

            # Draw a compact dark background pill for high contrast
            bg_y1 = max(0, y1 - text_h - 6)
            bg_y2 = y1
            bg_x1 = x1
            bg_x2 = min(w_img, x1 + text_w + 8)

            # If placing above goes off-image, place below bounding box
            if y1 < text_h + 8:
                bg_y1 = y2
                bg_y2 = min(h_img, y2 + text_h + 6)

            draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 0, 0))
            draw.text((bg_x1 + 4, bg_y1 + 2), label, fill=(0, 255, 0), font=font)

        img.save(output_path)
        print(f"--> Saved visualization to '{output_path}' (Font size: {font_size}px)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vietnamese Signboard Address OCR")
    parser.add_argument("image", type=str, help="Path to input signboard image")
    parser.add_argument("--ocr", type=str, choices=["paddle", "vietocr", "transformer"], default="paddle",
                        help="OCR engine: 'paddle' (recommended for signboards), 'vietocr', or 'transformer'")
    parser.add_argument("--transformer-model", type=str, default="microsoft/trocr-small-printed",
                        help="Hugging Face Transformer OCR model name or local path (default: microsoft/trocr-small-printed)")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="Path to YOLO weights")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--padding", type=int, default=4, help="Bounding box padding in pixels")
    parser.add_argument("--font-size", type=int, default=None, help="Overlay font size in pixels")
    parser.add_argument("--visualize", type=str, default=None, help="Path to save visualized output image")
    args = parser.parse_args()

    try:
        extractor = AddressExtractor(
            yolo_weights_path=args.weights,
            conf_threshold=args.conf,
            ocr_engine=args.ocr,
            transformer_model=args.transformer_model
        )
        res = extractor.extract(args.image, padding=args.padding)
        print("\n=== EXTRACTED RESULT ===")
        print(f"Status  : {res['status']}")
        print(f"Engine  : {res.get('engine', args.ocr)}")
        print(f"Address : {res['address']}")
        for idx, det in enumerate(res.get("detections", []), 1):
            print(f"  Line {idx}: '{det['cleaned_text']}' (Conf: {det['confidence']:.2f})")

        if args.visualize:
            extractor.visualize(args.image, res, output_path=args.visualize, font_size=args.font_size)

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
