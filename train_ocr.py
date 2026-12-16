import os
import argparse
import numpy as np

# Compatibility monkeypatches for imgaug and VietOCR under NumPy >= 2.0
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "float": [np.float16, np.float32, np.float64],
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "complex": [np.complex64, np.complex128],
        "others": [bool, object, bytes, str, np.void]
    }

_orig_fromstring = np.fromstring
def _compat_fromstring(string, dtype=float, count=-1, sep=""):
    if sep == "":
        return np.frombuffer(string, dtype=dtype, count=count)
    return _orig_fromstring(string, dtype=dtype, count=count, sep=sep)
np.fromstring = _compat_fromstring

import torch
from vietocr.tool.config import Cfg
from vietocr.model.trainer import Trainer

def train_signboard_ocr(
    data_root="data/synthetic_ocr",
    train_anno="train_labels.txt",
    val_anno="val_labels.txt",
    iters=5000,
    batch_size=16,
    export_path="weights/vietocr_signboard.pth",
    base_model="vgg_transformer"
):
    """
    Fine-tunes VietOCR on synthetic Vietnamese signboard text lines
    (condensed fonts, 3D drop-shadows, slat backgrounds).
    """
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("=" * 60)
    print("      FINE-TUNING OCR MODEL ON SIGNBOARD DATASET      ")
    print("=" * 60)
    print(f"--> Base model  : {base_model}")
    print(f"--> Device      : {device}")
    print(f"--> Data root   : {data_root}")
    print(f"--> Total Iters : {iters}, Batch Size: {batch_size}")
    print(f"--> Output      : {export_path}")

    train_anno_path = os.path.join(data_root, train_anno)
    val_anno_path = os.path.join(data_root, val_anno)
    if not (os.path.exists(train_anno_path) and os.path.exists(val_anno_path)):
        raise FileNotFoundError(
            f"Synthetic OCR annotations not found under '{data_root}' "
            f"(expected '{train_anno}' and '{val_anno}').\n"
            "Generate the synthetic dataset first with:\n"
            "  python tools/generate_synthetic_signs.py --train-count 5000 --val-count 500 --out-dir data/synthetic_ocr"
        )

    # Load base config
    config = Cfg.load_config_from_name(base_model)
    config["device"] = device

    # Dataset configuration
    config["dataset"]["name"] = "signboard_data"
    config["dataset"]["data_root"] = os.path.abspath(data_root)
    config["dataset"]["train_annotation"] = train_anno
    config["dataset"]["valid_annotation"] = val_anno

    # Trainer hyperparameters
    config["trainer"]["batch_size"] = batch_size
    config["trainer"]["print_every"] = 50
    config["trainer"]["valid_every"] = 250
    config["trainer"]["iters"] = iters
    config["trainer"]["export"] = export_path
    config["trainer"]["checkpoint"] = "weights/checkpoint_ocr.pth"
    config["trainer"]["log"] = "runs/ocr_train.log"

    # macOS MPS DataLoader optimizations (disable worker pickling for LMDB)
    config["dataloader"]["num_workers"] = 0
    config["dataloader"]["pin_memory"] = False

    os.makedirs("weights", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    print("\n--> Initializing Trainer and loading pretrained weights...")
    trainer = Trainer(config, pretrained=True)

    print("\n--> Starting training...")
    trainer.train()

    print("\n" + "=" * 60)
    print(f"--> Training finished! Best weights exported to:\n    {export_path}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune VietOCR on synthetic signboard dataset")
    parser.add_argument("--data-root", type=str, default="data/synthetic_ocr", help="Synthetic dataset root")
    parser.add_argument("--iters", type=int, default=5000, help="Training iterations (default: 5000)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument(
        "--base-model",
        type=str,
        default="vgg_transformer",
        help="VietOCR base model config (default: vgg_transformer; alternative: vgg_seq2seq)",
    )
    parser.add_argument(
        "--export-path",
        "--output",
        dest="export_path",
        type=str,
        default="weights/vietocr_signboard.pth",
        help="Destination path for fine-tuned weights (default: weights/vietocr_signboard.pth)",
    )
    args = parser.parse_args()

    train_signboard_ocr(
        data_root=args.data_root,
        iters=args.iters,
        batch_size=args.batch_size,
        export_path=args.export_path,
        base_model=args.base_model,
    )

