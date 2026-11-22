import os
import shutil
import cv2
from pathlib import Path

# Hand-drawn ground truth address bounding boxes [x1, y1, x2, y2] from test_dataset
ANNOTATIONS = {
    "test13.png": [266, 751, 1948, 932],
    "test14.png": [36, 1378, 3395, 1616],
    "test15.png": [289, 1084, 1830, 1300],
    "test16.png": [624, 817, 2666, 984],
    "test17.png": [371, 1223, 2557, 1466],
    "test18.png": [74, 909, 2609, 1097],
    "test19.png": [64, 1170, 2359, 1387],
    "test20.png": [50, 1366, 3449, 1664],
    "test21.png": [128, 1760, 2363, 1962],
    "test22.png": [103, 1092, 2275, 1272],
    "test23.png": [548, 1117, 2727, 1563],
    "test24.png": [45, 1730, 2970, 2112],
}

def main():
    clean_backup_dir = Path("data/clean_images_backup")
    src_dir = Path("data/test_dataset")
    img_train_dir = Path("data/images/train")
    lbl_train_dir = Path("data/labels/train")
    inspect_dir = Path("data/test_dataset/inspections/verified")

    img_train_dir.mkdir(parents=True, exist_ok=True)
    lbl_train_dir.mkdir(parents=True, exist_ok=True)
    inspect_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("      LABELING & MOVING 12 TEST SAMPLES TO TRAINING SET      ")
    print("=" * 60)

    for fname, (x1, y1, x2, y2) in sorted(ANNOTATIONS.items()):
        clean_path = clean_backup_dir / fname
        img_path = clean_path if clean_path.exists() else (src_dir / fname)
        if not img_path.exists():
            print(f"File not found: {img_path}")
            continue

        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]

        # Ensure box boundaries are within image
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        bw = x2 - x1
        bh = y2 - y1

        # YOLO format (class_id=0, x_center, y_center, w, h normalized)
        xc = (x1 + bw / 2.0) / w
        yc = (y1 + bh / 2.0) / h
        norm_w = bw / float(w)
        norm_h = bh / float(h)

        stem = img_path.stem
        lbl_path = lbl_train_dir / f"{stem}.txt"
        dest_img_path = img_train_dir / fname

        # 1. Write YOLO label
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write(f"0 {xc:.6f} {yc:.6f} {norm_w:.6f} {norm_h:.6f}\n")

        # 2. Copy image to data/images/train/
        shutil.copy2(img_path, dest_img_path)

        # 3. Create visual inspection overlay
        overlay = im.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), thickness=max(3, int(w * 0.002)))
        cv2.putText(
            overlay,
            f"address ({bw}x{bh})",
            (x1 + 10, max(30, y1 - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(1.0, w * 0.0006),
            (0, 255, 0),
            thickness=max(2, int(w * 0.0015))
        )
        inspect_path = inspect_dir / f"{stem}_overlay.jpg"
        # Resize inspection thumbnail for fast display
        thumb_h = 600
        thumb_w = int(w * (600.0 / h))
        cv2.imwrite(str(inspect_path), cv2.resize(overlay, (thumb_w, thumb_h)))

        print(f"Processed {fname} ({w}x{h}) -> Box: [{x1}, {y1}, {x2}, {y2}] -> {lbl_path.name}")

    print("\nSummary:")
    print(f" - Successfully added {len(ANNOTATIONS)} images to {img_train_dir}")
    print(f" - Successfully added {len(ANNOTATIONS)} labels to {lbl_train_dir}")
    print(f" - Visual verification overlays saved to {inspect_dir}")
    print(f" - Pristine holdout test set (test01 - test12) preserved in {src_dir}")

if __name__ == "__main__":
    main()

