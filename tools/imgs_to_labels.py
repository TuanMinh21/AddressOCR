import os
import sys
import re
import argparse
from pathlib import Path
import cv2
import numpy as np

# Resolve project root (one directory up from tools/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LABELS_DIR = str(PROJECT_ROOT / "data" / "labels" / "train")
DEFAULT_IMAGES_DIR = str(PROJECT_ROOT / "data" / "images" / "train")


def natural_key(file_path):
    """Sort filenames naturally (e.g., img1, img2, ..., img10, ..., img100)."""
    p = Path(file_path)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', p.name)]


def find_boxes_in_mask(mask, img_shape, min_ext=0.45, min_w=50, min_h=12, min_aspect=1.1):
    """
    Finds rectangular bounding box candidates within a color mask.
    Filters out background blobs, small text artifacts, and full-image boards.
    """
    h, w = img_shape[:2]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return []

    rects = []
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        aspect = bw / float(bh)

        # 1. Size & aspect ratio filters (real address boxes are wide horizontal banners)
        if bw < min_w or bh < min_h or aspect < min_aspect:
            continue

        # 2. Reject full signboard detections (e.g. entire billboard background)
        if bw > w * 0.90 and bh > h * 0.65:
            continue
        if bh > h * 0.45:
            continue

        area = bw * bh
        roi_mask = mask[by:by+bh, bx:bx+bw]
        density = np.count_nonzero(roi_mask) / float(area)

        # 3. Hollow frame check: Drawn address box has low red fill density (density <= 0.42)
        # Solid red letters and logos have density > 0.50!
        if density > 0.42:
            continue

        c_area = cv2.contourArea(c)
        extent = c_area / float(area) if area > 0 else 0

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.012 * peri, True)

        # 4. Geometric check: must be a 3-to-14 vertex rectangle with valid extent
        if 3 <= len(approx) <= 14 and extent >= min_ext:
            rects.append((bx, by, bw, bh))

    if not rects:
        return []

    # Expand slightly to cover outer line width
    expanded = []
    margin = 4
    for bx, by, bw, bh in rects:
        y1 = max(0, by - margin)
        y2 = min(h, by + bh + margin)
        x1 = max(0, bx - margin)
        x2 = min(w, bx + bw + margin)
        expanded.append((x1, y1, x2 - x1, y2 - y1))

    # Deduplicate: if an inner stroke was detected alongside outer, keep outer (the larger one)
    dedup = []
    for bx, by, bw, bh in expanded:
        is_inner = False
        for ox, oy, obw, obh in expanded:
            if (bx, by, bw, bh) != (ox, oy, obw, obh):
                if ox <= bx + 4 and oy <= by + 4 and (ox + obw) >= (bx + bw - 4) and (oy + obh) >= (by + bh - 4):
                    if (bw * bh) < (obw * obh):
                        is_inner = True
                        break
        if not is_inner:
            dedup.append((bx, by, bw, bh))

    # Filter out secondary non-banner fragments if a dominant address banner exists
    if len(dedup) > 1:
        max_aspect = max(b[2] / float(b[3]) for b in dedup)
        if max_aspect >= 2.5:
            dedup = [b for b in dedup if (b[2] / float(b[3])) >= 2.0]

    if len(dedup) > 1:
        max_w = max(b[2] for b in dedup)
        if max_w > 200:
            dedup = [b for b in dedup if b[2] >= 0.55 * max_w]

    return dedup


def extract_drawn_boxes(img, min_w=50, min_h=12, min_aspect=1.1, color="auto"):
    """
    Tiered extraction:
    - Tier 1: Red background signs (Peak saturation R >= 235, G in [20, 75])
    - Tier 2: Pure/Vibrant Red Annotation Tool (R - max(G,B) > 65 & R > 160)
    - Tier 3: Medium red difference (diff > 45 & R > 140)
    - Tier 4: Soft red fallback for compressed JPEGs (diff > 30 & R > 120)
    Stops at the highest-confidence tier to avoid false positives from natural sign colors.
    """
    h, w = img.shape[:2]
    b, g, r = cv2.split(img)
    diff = r.astype(int) - np.maximum(g, b).astype(int)

    # If green or blue is requested
    if color == "green":
        g_mask = ((g > 150) & (g.astype(int) > r.astype(int) * 1.4) & (g.astype(int) > b.astype(int) * 1.4)).astype(np.uint8) * 255
        return find_boxes_in_mask(g_mask, img.shape, min_ext=0.45, min_w=min_w, min_h=min_h, min_aspect=min_aspect), g_mask

    if color in ["blue", "cyan"]:
        b_mask = ((b > 160) & (b.astype(int) > r.astype(int) * 1.4)).astype(np.uint8) * 255
        return find_boxes_in_mask(b_mask, img.shape, min_ext=0.45, min_w=min_w, min_h=min_h, min_aspect=min_aspect), b_mask

    # Check if the signboard itself has a red background
    is_general_red = (r > 150) & (r.astype(int) > g.astype(int) * 1.3) & (r.astype(int) > b.astype(int) * 1.3)
    red_fraction = np.count_nonzero(is_general_red) / float(w * h)

    masks = []
    if red_fraction > 0.35:
        # For red-on-red signs, search peak-saturation red stroke first!
        masks.append((((r >= 235) & (g >= 20) & (g <= 75) & (b <= 45)).astype(np.uint8) * 255, 0.40))

    # Standard vibrant red marker
    masks.append((((diff > 65) & (r > 160)).astype(np.uint8) * 255, 0.45))
    masks.append((((diff > 45) & (r > 140)).astype(np.uint8) * 255, 0.30))
    masks.append((((diff > 30) & (r > 120)).astype(np.uint8) * 255, 0.20))

    for mask, min_ext in masks:
        boxes = find_boxes_in_mask(mask, img.shape, min_ext=min_ext, min_w=min_w, min_h=min_h, min_aspect=min_aspect)
        if boxes:
            return boxes, mask

    return [], masks[0][0]


def clean_image_inpainting(img, boxes, mask, margin=4):
    """
    Erases the drawn box outline using inpainting so YOLO trains on clean images.
    """
    h, w = img.shape[:2]
    box_mask = np.zeros_like(mask)

    for bx, by, bw, bh in boxes:
        y1 = max(0, by - margin)
        y2 = min(h, by + bh + margin)
        x1 = max(0, bx - margin)
        x2 = min(w, bx + bw + margin)
        box_mask[y1:y2, x1:x2] = mask[y1:y2, x1:x2]

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(box_mask, kernel, iterations=1)
    cleaned = cv2.inpaint(img, dilated, 3, cv2.INPAINT_TELEA)
    return cleaned


def process_image(img_path, output_lbl_dir, output_img_dir=None, class_id=0, min_w=50, min_h=12, color="auto"):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Skipping unreadable file: {img_path}")
        return 0

    h, w = img.shape[:2]
    boxes, mask = extract_drawn_boxes(img, min_w=min_w, min_h=min_h, color=color)

    stem = Path(img_path).stem
    lbl_file = Path(output_lbl_dir) / f"{stem}.txt"

    lines = []
    for bx, by, bw, bh in boxes:
        x_center = (bx + bw / 2.0) / w
        y_center = (by + bh / 2.0) / h
        norm_w = bw / float(w)
        norm_h = bh / float(h)
        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

    with open(lbl_file, "w", encoding="utf-8") as f:
        f.writelines(lines)

    if output_img_dir:
        cleaned_img = clean_image_inpainting(img, boxes, mask)
        clean_out_path = Path(output_img_dir) / Path(img_path).name
        cv2.imwrite(str(clean_out_path), cleaned_img)

    return len(boxes)


def main():
    parser = argparse.ArgumentParser(
        description="Convert images with drawn bounding boxes into YOLO labels (.txt) and clean training images."
    )
    parser.add_argument("--image", type=str, help="Path to a single image")
    parser.add_argument("--input_dir", type=str, help="Directory of annotated images with drawn boxes")
    parser.add_argument("--output_labels", type=str, default=DEFAULT_LABELS_DIR, help="Destination folder for YOLO .txt labels")
    parser.add_argument("--output_images", type=str, default=DEFAULT_IMAGES_DIR, help="Destination folder for clean images")
    parser.add_argument("--split_train", type=int, default=None,
                        help="Number of first images to put in training split (e.g. 90). The rest go to validation.")
    parser.add_argument("--val_labels", type=str, default=str(PROJECT_ROOT / "data" / "labels" / "val"),
                        help="Destination for validation labels when --split_train is used")
    parser.add_argument("--val_images", type=str, default=str(PROJECT_ROOT / "data" / "images" / "val"),
                        help="Destination for validation images when --split_train is used")
    parser.add_argument("--color", type=str, default="auto", choices=["auto", "red", "green", "blue", "cyan"],
                        help="Drawn box color (default: 'auto')")
    parser.add_argument("--class_id", type=int, default=0, help="Class ID for address (default: 0)")
    parser.add_argument("--min_width", type=int, default=50, help="Minimum width in pixels for address box (default: 50)")
    parser.add_argument("--min_height", type=int, default=12, help="Minimum height in pixels for address box (default: 12)")
    args = parser.parse_args()

    os.makedirs(args.output_labels, exist_ok=True)
    if args.output_images:
        os.makedirs(args.output_images, exist_ok=True)
    if args.split_train is not None:
        os.makedirs(args.val_labels, exist_ok=True)
        if args.val_images:
            os.makedirs(args.val_images, exist_ok=True)

    if args.image:
        files = [Path(args.image)]
    elif args.input_dir:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted([f for f in Path(args.input_dir).iterdir() if f.suffix.lower() in extensions], key=natural_key)
    else:
        print("Please provide --image <path> or --input_dir <path>.")
        sys.exit(1)

    total_images = len(files)
    print(f"Found {total_images} image(s) to process.")

    train_count = 0
    val_count = 0
    total_boxes = 0

    for idx, f in enumerate(files):
        if args.split_train is not None and idx >= args.split_train:
            dest_lbl = args.val_labels
            dest_img = args.val_images
            split_name = "VAL"
            val_count += 1
        else:
            dest_lbl = args.output_labels
            dest_img = args.output_images
            split_name = "TRAIN"
            train_count += 1

        count = process_image(
            img_path=f,
            output_lbl_dir=dest_lbl,
            output_img_dir=dest_img,
            class_id=args.class_id,
            min_w=args.min_width,
            min_h=args.min_height,
            color=args.color
        )
        total_boxes += count
        print(f"[{split_name} {idx+1}/{total_images}] {f.name}: found {count} address box(es)")

    print(f"\n================ SUMMARY ================")
    print(f"Processed: {total_images} images")
    if args.split_train is not None:
        print(f" - Train images : {train_count} -> {args.output_images}")
        print(f" - Train labels : {train_count} -> {args.output_labels}")
        print(f" - Val images   : {val_count} -> {args.val_images}")
        print(f" - Val labels   : {val_count} -> {args.val_labels}")
    print(f"Total address boxes extracted: {total_boxes}")


if __name__ == "__main__":
    main()
