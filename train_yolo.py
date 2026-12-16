import os
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

# Supported model shorthands / aliases
MODEL_ALIASES = {
    "yolo26": "yolo26n.pt",
    "yolov26": "yolo26n.pt",
    "26": "yolo26n.pt",
    "yolo26n": "yolo26n.pt",
    "yolov26n": "yolo26n.pt",
    "yolo26s": "yolo26s.pt",
    "yolov26s": "yolo26s.pt",
    "yolo26m": "yolo26m.pt",
    "yolov26m": "yolo26m.pt",
    "yolo26l": "yolo26l.pt",
    "yolo26x": "yolo26x.pt",
    "yolov8": "yolov8n.pt",
    "v8": "yolov8n.pt",
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolo11": "yolo11n.pt",
    "11": "yolo11n.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
}

def resolve_model_path(model_input: str) -> str:
    """
    Resolves model alias or path:
    - Checks aliases (e.g., 'yolo26' -> 'yolo26n.pt')
    - Checks weights/pretrained/ directory
    - Returns filename/path ready for YOLO loading
    """
    key = model_input.strip().lower()
    target = MODEL_ALIASES.get(key, model_input)

    # Check local weights/pretrained/ folder
    pretrained_path = Path("weights/pretrained") / target
    if pretrained_path.exists():
        return str(pretrained_path)

    # Check local workspace root
    if Path(target).exists():
        return target

    return target

def train_address_detector(
    data_yaml="data.yaml",
    model_name="yolo26n.pt",
    epochs=80,
    imgsz=640,
    batch=16,
    name=None,
    weights_out=None,
    update_default_weights=False,
):
    """
    Trains YOLO (including latest YOLO26) to detect Vietnamese address banners/boxes.
    Saves best weights named after the trained model (e.g. weights/best_yolo26n.pt).
    """
    resolved_model = resolve_model_path(model_name)
    model_stem = Path(resolved_model).stem

    # Auto-name experiment run directory and weights destination if not specified
    exp_name = name if name else f"address_{model_stem}"
    if not weights_out:
        weights_out = f"weights/best_{model_stem}.pt"

    # Detect best available compute device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"

    is_yolo26 = "yolo26" in model_stem.lower()

    print("=" * 70)
    print("        ADDRESS DETECTION TRAINING PIPELINE        ")
    print("=" * 70)
    print(f"--> Base Model           : {resolved_model} {'(YOLO26 NMS-Free Dual-Head)' if is_yolo26 else ''}")
    print(f"--> Compute Device       : {device}")
    print(f"--> Dataset Config       : {data_yaml}")
    print(f"--> Epochs / Batch / Size: {epochs} / {batch} / {imgsz}")
    print(f"--> Experiment Run Name  : {exp_name}")
    print(f"--> Target Weights Out   : {weights_out}")
    print("=" * 70)

    # Initialize model
    model = YOLO(resolved_model)

    # Absolute paths to ensure reliable output in all environments
    project_dir = os.path.abspath("runs/detect")
    data_path = os.path.abspath(data_yaml)

    # Execute training
    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        save=True,
        project=project_dir,
        name=exp_name,
        exist_ok=True,
    )

    # Locate best.pt produced by Ultralytics
    best_pt = os.path.join(project_dir, exp_name, "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs(os.path.dirname(weights_out), exist_ok=True)
        shutil.copy(best_pt, weights_out)
        print("\n" + "=" * 70)
        print(f"✅ Training completed successfully!")
        print(f"--> Best model saved to: {weights_out}")

        # Optionally update the default weights/best.pt for pipeline convenience
        if update_default_weights:
            default_weights = "weights/best.pt"
            shutil.copy(best_pt, default_weights)
            print(f"--> Default weights updated: {default_weights}")
        print("=" * 70 + "\n")
    else:
        print(f"⚠️ Warning: Could not locate expected best checkpoint at {best_pt}")

    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Train custom YOLO address detector (supports YOLO26, YOLOv8, YOLO11, etc.)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="Pretrained model or shorthand alias (default: 'yolo26n.pt'. Options: yolo26, yolo26n, yolo26s, yolov8n.pt, yolo11n.pt, etc.)"
    )
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs (default: 80)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution for training (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--name", type=str, default=None, help="Experiment run name in runs/detect/ (default: address_<model>)")
    parser.add_argument("--weights-out", type=str, default=None, help="Path for best weights (default: weights/best_<model>.pt)")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml dataset config")
    parser.add_argument(
        "--update-default",
        action="store_true",
        help="Also copy best checkpoint to weights/best.pt",
    )

    args = parser.parse_args()

    train_address_detector(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        weights_out=args.weights_out,
        update_default_weights=args.update_default,
    )
