import os
import shutil
import torch
from ultralytics import YOLO

def train_address_detector(
    data_yaml="data.yaml",
    model_name="yolov8n.pt",
    epochs=80,
    imgsz=640,
    batch=16,
    weights_out="weights/best.pt"
):
    """
    Trains YOLO to detect Vietnamese address banners/boxes.
    Saves the best weights to weights/best.pt.
    """
    # Detect best available device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"

    print(f"--> Using compute device: {device}")
    print(f"--> Base model: {model_name}")
    print(f"--> Config: {data_yaml}, Epochs: {epochs}, ImgSize: {imgsz}, Batch: {batch}")

    model = YOLO(model_name)

    project_dir = os.path.abspath("runs/detect")
    data_path = os.path.abspath(data_yaml)

    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        save=True,
        project=project_dir,
        name="address_yolo",
        exist_ok=True
    )

    # Check for best weights
    best_pt = os.path.join(project_dir, "address_yolo", "weights", "best.pt")
    if os.path.exists(best_pt):
        os.makedirs(os.path.dirname(weights_out), exist_ok=True)
        shutil.copy(best_pt, weights_out)
        print(f"--> Best model saved successfully to: {weights_out}")
    else:
        print(f"--> Warning: Could not locate {best_pt}")

    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train custom YOLO address detector")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained weights")
    args = parser.parse_args()

    train_address_detector(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_name=args.model
    )

