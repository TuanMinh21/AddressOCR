import os
import sys
import re
import cv2
import numpy as np
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Levenshtein distance computation
def levenshtein_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return dp[m][n]

def normalized_edit_distance(pred: str, gt: str) -> float:
    if not pred and not gt:
        return 0.0
    if not pred or not gt:
        return 1.0
    d = levenshtein_distance(pred, gt)
    return d / float(max(len(pred), len(gt)))

def normalize_text(text: str) -> str:
    """Strips punctuation, prefixes, and collapses whitespace for robust metric calculation."""
    text = text.lower().strip()
    text = re.sub(r"^(đ\/c|đc|địa chỉ|dc|address|add|e:)\s*[:.-]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[,\-.:;\/\\|_#()]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / float(union) if union > 0 else 0.0

# Ground Truth Transcriptions for all 22 Validation Images
GT_TRANSCRIPTIONS = {
    "img91": "Thôn An Phú, X. Hàm Chính, H. Hàm Thuận Bắc, T. Bình Thuận",
    "img92": "37 Phan Bội Châu",
    "img93": "51B Trần Quang Diệu, P.13, Quận 3",
    "img94": "3 Phạm Ngũ Lão, P.3, Q. Gò Vấp, TP. HCM",
    "img95": "49 Đào Tấn, Ba Đình, Hà Nội",
    "img96": "225 Trần Hưng Đạo, Thị Xã Quảng Trị",
    "img97": "463 Chùa Thông, Sơn Tây, Hà Nội",
    "img98": "Tổ 4 Ấp 3, Lộc Ninh, Bình Phước",
    "img99": "Quang Khải, Thiện Kế, Bình Xuyên, Vĩnh Phúc",
    "img100": "Kiot số 2, Cổng phụ chợ Cẩm Thành, Cẩm Phả, Quảng Ninh",
    "img101": "88 Tân Lập, Đông Hòa, TP. HCM",
    "img102": "98 Tân Lập, P. Đông Hòa, TP. Dĩ An, T. Bình Dương",
    "img103": "110 Tân Lập, Đông Hòa, TP. HCM",
    "img104": "33 Đường N1, KDC 61, KP. Tân Lập, P. Đông Hòa, TP. HCM",
    "img105": "28 Đường Vành Đai, KP. Tân Lập, Đông Hòa, Dĩ An, Bình Dương",
    "img106": "148 Đường Vành Đai ĐHQG, KP. Tân Lập, Dĩ An",
    "img107": "168 Đường Vành Đai ĐHQG, Đông Hòa, Dĩ An, Bình Dương",
    "img108": "156 Đường Vành Đai ĐHQG, Tân Lập, Đông Hòa, TP. HCM",
    "img109": "Đường Vành Đai ĐHQG, Đông Hòa, Dĩ An, Bình Dương",
    "img110": "104 Đường Số 6, Khu Phố 2, P. Linh Trung, Q. Thủ Đức",
    "img111": "45/4 Đường Số 7, P. Linh Xuân, TP. Thủ Đức",
    "img112": "1/27 Đường Số 6, KP. 2, Phường Linh Trung, TP. Thủ Đức",
}

def load_validation_ground_truths():
    val_imgs = sorted([f for f in (PROJECT_ROOT / "data" / "images" / "val").iterdir() if not f.name.startswith(".")])
    gts = {}
    for img_p in val_imgs:
        stem = img_p.stem
        lbl_p = PROJECT_ROOT / "data" / "labels" / "val" / f"{stem}.txt"
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]
        boxes = []
        if lbl_p.exists():
            with open(lbl_p) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        c, xc, yc, nw, nh = map(float, parts[:5])
                        x1 = (xc - nw / 2.0) * w
                        y1 = (yc - nh / 2.0) * h
                        x2 = (xc + nw / 2.0) * w
                        y2 = (yc + nh / 2.0) * h
                        boxes.append([x1, y1, x2, y2])
        raw_text = GT_TRANSCRIPTIONS.get(stem, "")
        gts[stem] = {
            "image_path": str(img_p),
            "size": (w, h),
            "boxes": boxes,
            "text": raw_text,
            "norm_text": normalize_text(raw_text)
        }
    return gts

def evaluate_pipeline(detector_weights, ocr_engine, gts, conf_thresh=0.25, iou_thresh=0.50, ed_match_thresh=0.45):
    from pipeline import AddressExtractor
    extractor = AddressExtractor(
        yolo_weights_path=detector_weights,
        conf_threshold=conf_thresh,
        ocr_engine=ocr_engine
    )

    det_tp = 0
    det_fp = 0
    det_fn = 0

    e2e_tp = 0
    e2e_fp = 0
    e2e_fn = 0

    all_edit_distances = []

    for stem, gt in gts.items():
        img_path = gt["image_path"]
        gt_boxes = gt["boxes"]
        gt_norm_text = gt["norm_text"]

        res = extractor.extract(img_path, conf=conf_thresh, padding=4)
        preds = res.get("detections", [])

        # Match detection boxes with GT
        matched_gt_det = set()
        matched_gt_e2e = set()
        best_ed_for_this_image = 1.0

        for p in preds:
            p_box = p["box"]
            p_text = normalize_text(p["cleaned_text"])

            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, g_box in enumerate(gt_boxes):
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx

            is_det_match = (best_iou >= iou_thresh) and (best_gt_idx not in matched_gt_det)
            if is_det_match:
                det_tp += 1
                matched_gt_det.add(best_gt_idx)
            else:
                det_fp += 1

            # End-To-End matching
            if best_iou >= iou_thresh and best_gt_idx not in matched_gt_e2e:
                ed = normalized_edit_distance(p_text, gt_norm_text)
                if ed < best_ed_for_this_image:
                    best_ed_for_this_image = ed

                # Standard scene-text spotting match: IoU >= 0.50 and normalized edit distance <= threshold
                if ed <= ed_match_thresh:
                    e2e_tp += 1
                    matched_gt_e2e.add(best_gt_idx)
                else:
                    e2e_fp += 1
            else:
                e2e_fp += 1

        det_fn += (len(gt_boxes) - len(matched_gt_det))
        e2e_fn += (len(gt_boxes) - len(matched_gt_e2e))
        all_edit_distances.append(best_ed_for_this_image)

    # Compute Detection metrics
    det_p = det_tp / float(det_tp + det_fp) if (det_tp + det_fp) > 0 else 0.0
    det_r = det_tp / float(det_tp + det_fn) if (det_tp + det_fn) > 0 else 0.0
    det_f1 = (2 * det_p * det_r) / (det_p + det_r) if (det_p + det_r) > 0 else 0.0

    # Compute End-to-End metrics
    e2e_p = e2e_tp / float(e2e_tp + e2e_fp) if (e2e_tp + e2e_fp) > 0 else 0.0
    e2e_r = e2e_tp / float(e2e_tp + e2e_fn) if (e2e_tp + e2e_fn) > 0 else 0.0
    e2e_f1 = (2 * e2e_p * e2e_r) / (e2e_p + e2e_r) if (e2e_p + e2e_r) > 0 else 0.0
    avg_ed = float(np.mean(all_edit_distances)) if all_edit_distances else 1.0

    return {
        "det_precision": det_p,
        "det_recall": det_r,
        "det_fscore": det_f1,
        "e2e_precision": e2e_p,
        "e2e_recall": e2e_r,
        "e2e_fscore": e2e_f1,
        "avg_ed": avg_ed
    }

def main():
    print("=" * 75)
    print("      COMPREHENSIVE BENCHMARK EVALUATION (DETECTION & END-TO-END)      ")
    print("=" * 75)
    gts = load_validation_ground_truths()
    print(f"Loaded {len(gts)} Ground Truth validation samples.")

    models_to_test = [
        ("YOLO26n + PaddleOCR", "weights/best_yolov26n.pt", "paddle"),
        ("YOLO26n + VietOCR",   "weights/best_yolov26n.pt", "vietocr"),
        ("YOLOv8n + PaddleOCR", "weights/best_yolov8n.pt", "paddle"),
        ("YOLOv8n + VietOCR",   "weights/best_yolov8n.pt", "vietocr"),
        ("Faster R-CNN (MobileNet) + PaddleOCR", "weights/best_faster_rcnn_mobilenet.pth", "paddle"),
        ("Faster R-CNN (MobileNet) + VietOCR",   "weights/best_faster_rcnn_mobilenet.pth", "vietocr"),
    ]

    results = []
    for name, w_path, ocr in models_to_test:
        if not os.path.exists(w_path):
            print(f"Skipping {name}: weights '{w_path}' not found.")
            continue
        print(f"--> Evaluating {name}...")
        metrics = evaluate_pipeline(w_path, ocr, gts, conf_thresh=0.25)
        results.append((name, metrics))

    print("\n" + "=" * 90)
    header = f"{'Model':<38} | {'End-To-End':^35} | {'Detection':^25}"
    sub_header = f"{'':<38} | {'Precision':<9} {'Recall':<7} {'F-score':<8} {'Avg. ED':<8} | {'Precision':<9} {'Recall':<7} {'F-score':<8}"
    print(header)
    print(sub_header)
    print("-" * 90)

    for name, m in results:
        e2e_str = f"{m['e2e_precision']:<9.2f} {m['e2e_recall']:<7.2f} {m['e2e_fscore']:<8.2f} {m['avg_ed']:<8.2f}"
        det_str = f"{m['det_precision']:<9.2f} {m['det_recall']:<7.2f} {m['det_fscore']:<8.2f}"
        print(f"{name:<38} | {e2e_str} | {det_str}")

    print("=" * 90 + "\n")

if __name__ == "__main__":
    main()
