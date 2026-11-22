import os
import sys
import time
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
import torchvision.transforms.functional as F
from PIL import Image
import numpy as np


class AddressDataset(Dataset):
    """
    Dataset loader for Vietnamese Storefront Address detection.
    Reads images from images_dir and YOLO-formatted bounding boxes from labels_dir.
    Converts normalized (xc, yc, w, h) to absolute pixel boxes (x1, y1, x2, y2).
    """

    def __init__(self, images_dir: str, labels_dir: str, max_size: int = 1024, is_train: bool = True):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.max_size = max_size
        self.is_train = is_train

        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        self.image_files = sorted(
            [f for f in self.images_dir.iterdir() if f.suffix.lower() in valid_exts and not f.name.startswith(".")]
        )

        if len(self.image_files) == 0:
            raise FileNotFoundError(f"No images found in '{images_dir}'")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        # Resize image to max_size while maintaining aspect ratio
        scale = 1.0
        if max(orig_w, orig_h) > self.max_size:
            scale = self.max_size / float(max(orig_w, orig_h))
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            image = image.resize((new_w, new_h), Image.BILINEAR)
            w, h = new_w, new_h
        else:
            w, h = orig_w, orig_h

        # Read YOLO label file: class xc yc nw nh (normalized 0..1)
        lbl_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes = []
        labels = []

        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, nw, nh = map(float, parts[:5])
                        x1 = max(0.0, (xc - nw / 2.0) * w)
                        y1 = max(0.0, (yc - nh / 2.0) * h)
                        x2 = min(float(w), (xc + nw / 2.0) * w)
                        y2 = min(float(h), (yc + nh / 2.0) * h)

                        # Enforce valid bounding boxes (positive width & height)
                        if (x2 - x1) >= 4.0 and (y2 - y1) >= 4.0:
                            boxes.append([x1, y1, x2, y2])
                            labels.append(1)  # Class 1: address (0 is background in Faster R-CNN)

        # Basic data augmentation for training: Random Horizontal Flip (p=0.5)
        if self.is_train and len(boxes) > 0 and np.random.rand() > 0.5:
            image = F.hflip(image)
            flipped_boxes = []
            for b in boxes:
                new_x1 = w - b[2]
                new_x2 = w - b[0]
                flipped_boxes.append([new_x1, b[1], new_x2, b[3]])
            boxes = flipped_boxes

        tensor_img = F.to_tensor(image)

        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
        else:
            # Handle background/negative images without ground truth
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w]),
            "img_scale": torch.tensor([scale]),
        }

        return tensor_img, target


def collate_fn(batch):
    """Custom collator for detection batches (variable number of boxes per image)."""
    return tuple(zip(*batch))


def create_faster_rcnn_model(backbone: str = "resnet50", num_classes: int = 2) -> nn.Module:
    """
    Creates and initializes a Faster R-CNN model with specified backbone.
    num_classes: 2 (0=background, 1=address).
    """
    backbone_lower = backbone.lower()
    if "mobilenet" in backbone_lower:
        print("--> Initializing Faster R-CNN MobileNetV3-Large FPN...")
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    else:
        print("--> Initializing Faster R-CNN ResNet-50 FPN V2...")
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    # Replace box predictor head for address detection (2 classes)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def evaluate_model(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Tuple[float, float, float]:
    """
    Evaluates Faster R-CNN on validation split:
    Returns (mAP@0.50, Mean Precision, Mean Recall).
    """
    model.eval()
    all_ap50 = []
    all_precisions = []
    all_recalls = []

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            predictions = model(images)

            for pred, target in zip(predictions, targets):
                gt_boxes = target["boxes"].to(device)
                pred_boxes = pred["boxes"].to(device)
                pred_scores = pred["scores"].to(device)

                # Filter predictions with score > 0.20
                keep = pred_scores >= 0.20
                pred_boxes = pred_boxes[keep]
                pred_scores = pred_scores[keep]

                n_gt = len(gt_boxes)
                n_pred = len(pred_boxes)

                if n_gt == 0:
                    if n_pred == 0:
                        all_ap50.append(1.0)
                        all_precisions.append(1.0)
                        all_recalls.append(1.0)
                    else:
                        all_ap50.append(0.0)
                        all_precisions.append(0.0)
                        all_recalls.append(1.0)
                    continue

                if n_pred == 0:
                    all_ap50.append(0.0)
                    all_precisions.append(0.0)
                    all_recalls.append(0.0)
                    continue

                # Sort predictions by score descending
                order = torch.argsort(pred_scores, descending=True)
                pred_boxes = pred_boxes[order]

                ious = box_iou(pred_boxes, gt_boxes)
                matched_gt = set()
                tp = torch.zeros(n_pred, device=device)
                fp = torch.zeros(n_pred, device=device)

                for i in range(n_pred):
                    max_iou, max_idx = ious[i].max(dim=0)
                    if max_iou >= 0.50 and max_idx.item() not in matched_gt:
                        tp[i] = 1.0
                        matched_gt.add(max_idx.item())
                    else:
                        fp[i] = 1.0

                acc_tp = torch.cumsum(tp, dim=0)
                acc_fp = torch.cumsum(fp, dim=0)
                prec = acc_tp / (acc_tp + acc_fp + 1e-9)
                rec = acc_tp / float(n_gt)

                # 11-point interpolated AP
                ap = 0.0
                for t in torch.linspace(0, 1.0, 11):
                    mask = rec >= t
                    if mask.any():
                        ap += float(prec[mask].max())
                ap /= 11.0

                all_ap50.append(ap)
                all_precisions.append(float(prec[-1]))
                all_recalls.append(float(rec[-1]))

    mean_map50 = float(np.mean(all_ap50)) if all_ap50 else 0.0
    mean_p = float(np.mean(all_precisions)) if all_precisions else 0.0
    mean_r = float(np.mean(all_recalls)) if all_recalls else 0.0

    return mean_map50, mean_p, mean_r


def train_faster_rcnn(
    images_train: str = "data/images/train",
    labels_train: str = "data/labels/train",
    images_val: str = "data/images/val",
    labels_val: str = "data/labels/val",
    backbone: str = "resnet50",
    epochs: int = 40,
    batch_size: int = 4,
    lr: float = 0.005,
    max_size: int = 1024,
    weights_out: str = None,
    name: str = None,
    optimizer_type: str = "sgd",
):
    """
    Full training & validation routine for Faster R-CNN address detection.
    """
    # Detect compute device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    backbone_key = "mobilenet" if "mobilenet" in backbone.lower() else "resnet50"
    exp_name = name if name else f"address_faster_rcnn_{backbone_key}"
    if not weights_out:
        weights_out = f"weights/best_faster_rcnn_{backbone_key}.pth"

    run_dir = Path("runs/detect") / exp_name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    Path(weights_out).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("      FASTER R-CNN ADDRESS DETECTION TRAINING PIPELINE      ")
    print("=" * 70)
    print(f"--> Backbone Architecture : {backbone_key.upper()}")
    print(f"--> Compute Device        : {device}")
    print(f"--> Training Images/Labels: {images_train} / {labels_train}")
    print(f"--> Validation Set        : {images_val} / {labels_val}")
    print(f"--> Epochs / Batch / Size : {epochs} / {batch_size} / {max_size}")
    print(f"--> Optimizer / Base LR   : {optimizer_type.upper()} / {lr}")
    print(f"--> Target Weights Out    : {weights_out}")
    print("=" * 70)

    # 1. Datasets & Loaders
    train_dataset = AddressDataset(images_train, labels_train, max_size=max_size, is_train=True)
    val_dataset = AddressDataset(images_val, labels_val, max_size=max_size, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # 0 for maximum stability on macOS MPS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    print(f"Loaded {len(train_dataset)} training samples, {len(val_dataset)} validation samples.")

    # 2. Model
    model = create_faster_rcnn_model(backbone=backbone_key, num_classes=2)
    model.to(device)

    # 3. Optimizer & Scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_type.lower() == "adamw":
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    # 4. Training Loop
    best_map50 = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = 0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()

            epoch_loss += losses.item()
            batch_count += 1

        lr_scheduler.step()
        avg_loss = epoch_loss / max(1, batch_count)

        # Validation every epoch
        val_map50, val_p, val_r = evaluate_model(model, val_loader, device)

        is_best = val_map50 > best_map50
        if is_best:
            best_map50 = val_map50
            # Save checkpoints
            checkpoint_data = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "backbone": backbone_key,
                "mAP50": val_map50,
                "precision": val_p,
                "recall": val_r,
                "max_size": max_size,
            }
            torch.save(checkpoint_data, weights_dir / "best.pth")
            torch.save(checkpoint_data, weights_out)

        marker = "⭐ [BEST]" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Loss: {avg_loss:.4f} | "
            f"Val mAP@0.50: {val_map50:.4f} | "
            f"P: {val_p:.4f} | "
            f"R: {val_r:.4f} {marker}"
        )

    # Save last weights
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "backbone": backbone_key,
            "mAP50": val_map50,
            "max_size": max_size,
        },
        weights_dir / "last.pth",
    )

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("✅ Faster R-CNN Training Completed!")
    print(f"--> Total Training Time : {elapsed / 60.0:.2f} minutes")
    print(f"--> Highest Val mAP@0.50: {best_map50:.4f}")
    print(f"--> Saved Best Model to : {weights_out}")
    print(f"--> Run Artifacts in    : {run_dir}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Faster R-CNN for Storefront Address Detection")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=["resnet50", "resnet50_v2", "mobilenet", "mobilenet_v3"],
        help="Backbone network: 'resnet50' (ResNet-50 FPN V2) or 'mobilenet' (MobileNetV3-Large)",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs (default: 40)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate (default: 0.005 for SGD, 0.0001 for AdamW)")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"], help="Optimizer: 'sgd' or 'adamw'")
    parser.add_argument("--imgsz", type=int, default=1024, help="Max image dimension (default: 1024)")
    parser.add_argument("--name", type=str, default=None, help="Experiment run name (default: address_faster_rcnn_<backbone>)")
    parser.add_argument("--weights-out", type=str, default=None, help="Destination .pth file (default: weights/best_faster_rcnn_<backbone>.pth)")
    parser.add_argument("--images-train", type=str, default="data/images/train", help="Train images directory")
    parser.add_argument("--labels-train", type=str, default="data/labels/train", help="Train labels directory")
    parser.add_argument("--images-val", type=str, default="data/images/val", help="Val images directory")
    parser.add_argument("--labels-val", type=str, default="data/labels/val", help="Val labels directory")

    args = parser.parse_args()

    train_faster_rcnn(
        images_train=args.images_train,
        labels_train=args.labels_train,
        images_val=args.images_val,
        labels_val=args.labels_val,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        max_size=args.imgsz,
        weights_out=args.weights_out,
        name=args.name,
        optimizer_type=args.optimizer,
    )
