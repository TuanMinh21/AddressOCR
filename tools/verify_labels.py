import os
import re
import argparse
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def natural_key(file_path):
    p = Path(file_path)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', p.name)]

def draw_boxes_on_image(img, label_path):
    """Draws YOLO normalized bounding boxes on image."""
    h, w = img.shape[:2]
    out_img = img.copy()

    if not os.path.exists(label_path):
        return out_img, []

    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            xc, yc, nw, nh = map(float, parts[1:5])
            x1 = max(0, int((xc - nw / 2.0) * w))
            y1 = max(0, int((yc - nh / 2.0) * h))
            x2 = min(w, int((xc + nw / 2.0) * w))
            y2 = min(h, int((yc + nh / 2.0) * h))
            boxes.append((x1, y1, x2 - x1, y2 - y1))

            # Draw green box
            cv2.rectangle(out_img, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # Draw label banner
            label = "address"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(out_img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, max(th + 8, y1)), (0, 255, 0), -1)
            cv2.putText(out_img, label, (x1 + 3, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return out_img, boxes


def generate_gallery_html(output_dir, train_items, val_items):
    """Generates a clean HTML gallery to quickly inspect all images with bounding boxes."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AddressOCR - Dataset Label Verification</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #121212; color: #fff; margin: 0; padding: 20px; }
        h1, h2 { color: #4CAF50; border-bottom: 1px solid #333; padding-bottom: 8px; }
        .meta { font-size: 14px; color: #aaa; margin-bottom: 20px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; margin-bottom: 40px; }
        .card { background: #1e1e1e; border: 1px solid #333; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
        .card img { width: 100%; height: 220px; object-fit: contain; background: #000; border-bottom: 1px solid #333; }
        .info { padding: 10px 14px; font-size: 13px; display: flex; justify-content: space-between; align-items: center; }
        .badge { background: #2e7d32; color: #fff; padding: 2px 8px; border-radius: 12px; font-weight: bold; font-size: 12px; }
    </style>
</head>
<body>
    <h1>AddressOCR - Dataset Label Verification Gallery</h1>
    <div class="meta">Review all bounding boxes overlaid in <b>green</b>. If an address box is correctly highlighted, it is ready for training.</div>
"""

    for section_name, items in [("Validation Set (10 images)", val_items), ("Training Set (90 images)", train_items)]:
        html += f"    <h2>{section_name}</h2>\n    <div class=\"grid\">\n"
        for rel_img_path, filename, n_boxes in items:
            html += f"""        <div class="card">
            <a href="{rel_img_path}" target="_blank">
                <img src="{rel_img_path}" alt="{filename}" loading="lazy">
            </a>
            <div class="info">
                <span><b>{filename}</b></span>
                <span class="badge">{n_boxes} box(es)</span>
            </div>
        </div>\n"""
        html += "    </div>\n"

    html += "</body>\n</html>"

    gallery_path = Path(output_dir) / "gallery.html"
    with open(gallery_path, "w", encoding="utf-8") as f:
        f.write(html)
    return gallery_path


def main():
    parser = argparse.ArgumentParser(description="Verify and visualize all extracted YOLO labels on images.")
    parser.add_argument("--data_dir", type=str, default=str(PROJECT_ROOT / "data"), help="Path to data directory")
    parser.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "data" / "inspections"), help="Path to save inspected images")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)

    train_img_dir = data_dir / "images" / "train"
    train_lbl_dir = data_dir / "labels" / "train"
    val_img_dir = data_dir / "images" / "val"
    val_lbl_dir = data_dir / "labels" / "val"

    out_train = out_dir / "train"
    out_val = out_dir / "val"
    out_train.mkdir(parents=True, exist_ok=True)
    out_val.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    train_files = sorted([f for f in train_img_dir.iterdir() if f.suffix.lower() in extensions], key=natural_key)
    val_files = sorted([f for f in val_img_dir.iterdir() if f.suffix.lower() in extensions], key=natural_key)

    train_items = []
    print(f"Generating visual verification for {len(train_files)} training images...")
    for f in train_files:
        lbl = train_lbl_dir / f"{f.stem}.txt"
        img = cv2.imread(str(f))
        if img is None:
            continue
        vis, boxes = draw_boxes_on_image(img, str(lbl))
        out_path = out_train / f.name
        cv2.imwrite(str(out_path), vis)
        rel_path = f"train/{f.name}"
        train_items.append((rel_path, f.name, len(boxes)))

    val_items = []
    print(f"Generating visual verification for {len(val_files)} validation images...")
    for f in val_files:
        lbl = val_lbl_dir / f"{f.stem}.txt"
        img = cv2.imread(str(f))
        if img is None:
            continue
        vis, boxes = draw_boxes_on_image(img, str(lbl))
        out_path = out_val / f.name
        cv2.imwrite(str(out_path), vis)
        rel_path = f"val/{f.name}"
        val_items.append((rel_path, f.name, len(boxes)))

    gallery_path = generate_gallery_html(out_dir, train_items, val_items)

    print("\n================ VERIFICATION COMPLETE ================")
    print(f"Inspected images saved to : {out_dir}")
    print(f"Visual Gallery HTML saved to : {gallery_path}")
    print("Open the gallery HTML in your browser to inspect all 100 images at once:")
    print(f"  open '{gallery_path}'")


if __name__ == "__main__":
    main()

