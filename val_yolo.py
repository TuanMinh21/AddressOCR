import os
import argparse
import torch
from ultralytics import YOLO

def evaluate(
    weights="weights/best.pt",
    data_yaml="data.yaml",
    conf=0.25,
    iou=0.6,
    imgsz=640,
    split="val",
    name="val_eval"
):
    """
    Evaluates trained YOLO address detector model on validation split.
    """
    if not os.path.exists(weights):
        if "best_yolo26" in weights and os.path.exists(weights.replace("best_yolo26", "best_yolov26")):
            weights = weights.replace("best_yolo26", "best_yolov26")
        elif "best_yolov26" in weights and os.path.exists(weights.replace("best_yolov26", "best_yolo26")):
            weights = weights.replace("best_yolov26", "best_yolo26")
        else:
            raise FileNotFoundError(f"Weights file not found at: {weights}")

    # Detect device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"

    project_dir = os.path.abspath("runs/detect")
    data_path = os.path.abspath(data_yaml)

    print(f"--> Evaluating weights: {weights}")
    print(f"--> Split: {split}, Device: {device}, Conf: {conf}, IoU: {iou}, Run Name: {name}")

    model = YOLO(weights)
    metrics = model.val(
        data=data_path,
        split=split,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        project=project_dir,
        name=name,
        exist_ok=True,
        save_json=False,
        plots=True
    )

    print("\n" + "=" * 45)
    print("         VALIDATION EVALUATION METRICS       ")
    print("=" * 45)
    print(f"  Precision    : {metrics.box.mp:.4f} ({metrics.box.mp * 100:.1f}%)")
    print(f"  Recall       : {metrics.box.mr:.4f} ({metrics.box.mr * 100:.1f}%)")
    print(f"  mAP @ 50     : {metrics.box.map50:.4f} ({metrics.box.map50 * 100:.1f}%)")
    print(f"  mAP @ 50-95  : {metrics.box.map:.4f} ({metrics.box.map * 100:.1f}%)")
    print("=" * 45)
    print(f"--> Prediction visualizations saved in:\n    {os.path.join(project_dir, name)}\n")

    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on validation set")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="Path to weights file")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--split", type=str, default="val", help="Dataset split (val or train)")
    parser.add_argument("--name", type=str, default="val_eval", help="Output folder name inside runs/detect/")
    args = parser.parse_args()

    evaluate(
        weights=args.weights,
        data_yaml=args.data,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        split=args.split,
        name=args.name
    )

