import os
import shutil
import random
from pathlib import Path

def split_dataset(source_img_dir, source_lbl_dir, target_data_dir="data", val_ratio=0.2, seed=42):
    """
    Splits image and YOLO label files into train and val directories.
    Expects corresponding pairs: <name>.jpg/.png and <name>.txt
    """
    random.seed(seed)
    source_img_path = Path(source_img_dir)
    source_lbl_path = Path(source_lbl_dir)
    target_path = Path(target_data_dir)

    train_img_dir = target_path / "images" / "train"
    val_img_dir = target_path / "images" / "val"
    train_lbl_dir = target_path / "labels" / "train"
    val_lbl_dir = target_path / "labels" / "val"

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [f for f in source_img_path.iterdir() if f.suffix.lower() in image_extensions]

    if not images:
        print(f"No images found in {source_img_dir}!")
        return

    random.shuffle(images)
    n_val = int(len(images) * val_ratio)
    val_imgs = set(images[:n_val])

    train_count = 0
    val_count = 0
    missing_labels = 0

    for img_file in images:
        is_val = img_file in val_imgs
        dest_img_dir = val_img_dir if is_val else train_img_dir
        dest_lbl_dir = val_lbl_dir if is_val else train_lbl_dir

        # Copy image
        shutil.copy(img_file, dest_img_dir / img_file.name)

        # Copy corresponding label file if exists
        lbl_file = source_lbl_path / f"{img_file.stem}.txt"
        if lbl_file.exists():
            shutil.copy(lbl_file, dest_lbl_dir / lbl_file.name)
        else:
            # If no label, create an empty file (negative background sample in YOLO)
            (dest_lbl_dir / f"{img_file.stem}.txt").touch()
            missing_labels += 1

        if is_val:
            val_count += 1
        else:
            train_count += 1

    print(f"Dataset split complete:")
    print(f" - Train images: {train_count}")
    print(f" - Validation images: {val_count}")
    if missing_labels > 0:
        print(f" - Warning: {missing_labels} images had no corresponding .txt label (treated as empty/background)")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Split dataset into train and val splits.")
    parser.add_argument("--images", type=str, required=True, help="Directory containing raw images")
    parser.add_argument("--labels", type=str, required=True, help="Directory containing YOLO txt labels")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio (default: 0.2)")
    args = parser.parse_args()

    split_dataset(args.images, args.labels, val_ratio=args.val_ratio)

