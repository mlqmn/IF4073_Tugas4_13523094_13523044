import argparse
import json
from pathlib import Path
import shutil

import numpy as np


# Not imported from recognition, so training does not need the HOG build of OpenCV
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATASET = ROOT / "data" / "IF4073-Tugas4-Dataset"
TASKS = ("rock-paper-scissors", "playing-cards")


# Horizontal flips mirror rank glyphs, so cards only use rotation-free augmentation
AUGMENTATION = {
    "rock-paper-scissors": {"fliplr": 0.5},
    "playing-cards": {"fliplr": 0.0},
}


def best_confidence(detector, data, imgsz, device):
    """Confidence threshold at the peak of the validation F1 curve."""
    metrics = detector.val(data=data, split="val", imgsz=imgsz, device=device, plots=False, verbose=False)
    curve = np.asarray(metrics.box.f1_curve).mean(axis=0)
    return float(np.asarray(metrics.box.px)[int(curve.argmax())])


def train(task, base, epochs, imgsz, batch, device, workers):
    from ultralytics import YOLO

    data = DATASET / task / "data.yaml"
    detector = YOLO(base)
    detector.train(
        data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device, workers=workers,
        project=str(ROOT / "runs"), name=task, exist_ok=True, seed=0, deterministic=True,
        patience=max(10, epochs // 4), plots=True, **AUGMENTATION[task],
    )
    weights = ROOT / "runs" / task / "weights" / "best.pt"
    detector = YOLO(weights)
    settings = {
        "base": base,
        "imgsz": imgsz,
        "iou": 0.7,
        "conf": best_confidence(detector, str(data), imgsz, device),
    }
    MODELS.mkdir(exist_ok=True)
    shutil.copyfile(weights, MODELS / f"{task}-yolo.pt")
    (MODELS / f"{task}-yolo.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"{task} | {weights} -> {MODELS / f'{task}-yolo.pt'} | {settings}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO pada train set dan pilih confidence pada valid set")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--base", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for task in [args.task] if args.task else TASKS:
        train(task, args.base, args.epochs, args.imgsz, args.batch, args.device, args.workers)


if __name__ == "__main__":
    main()
