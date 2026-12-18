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


IOU = 0.7


def best_confidence(detector, task, imgsz, device):
    """Highest confidence threshold that keeps the best accuracy on the valid split.

    Every image holds exactly one object and the top box is the prediction, so the threshold only
    decides when to give up; the F1 peak of the detection curves rejects many correct top boxes.
    """
    import yaml

    data = DATASET / task / "data.yaml"
    names = yaml.safe_load(data.read_text(encoding="utf-8"))["names"]
    images = sorted((data.parent / "valid" / "images").iterdir())
    top, right = [], []
    for path in images:
        # One image per call: a list source makes ultralytics hold the whole split in memory
        result = detector.predict(str(path), conf=0.001, iou=IOU, imgsz=imgsz, device=device, verbose=False)[0]
        truth = int((path.parent.parent / "labels" / f"{path.stem}.txt").read_text(encoding="utf-8").split()[0])
        boxes = result.boxes
        best = int(boxes.conf.argmax()) if len(boxes) else None
        top.append(float(boxes.conf[best]) if best is not None else 0.0)
        right.append(best is not None and result.names[int(boxes.cls[best])] == names[truth])
    top, right = np.array(top), np.array(right)
    candidates = np.unique(np.append(top[right], 0.001))
    accuracy = np.array([np.mean((top >= value) & right) for value in candidates])
    best = candidates[accuracy == accuracy.max()].max()
    return float(best), float(accuracy.max())


def select(task, base, imgsz, device):
    from ultralytics import YOLO

    conf, accuracy = best_confidence(YOLO(MODELS / f"{task}-yolo.pt"), task, imgsz, device)
    settings = {"base": base, "imgsz": imgsz, "iou": IOU, "conf": conf, "valid_accuracy": accuracy}
    (MODELS / f"{task}-yolo.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"{task} | {settings}", flush=True)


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
    MODELS.mkdir(exist_ok=True)
    shutil.copyfile(weights, MODELS / f"{task}-yolo.pt")
    print(f"{task} | {weights} -> {MODELS / f'{task}-yolo.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO pada train set dan pilih confidence pada valid set")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--base", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--select-only", action="store_true",
                        help="lewati training, pilih ulang confidence untuk bobot di models/")
    args = parser.parse_args()
    for task in [args.task] if args.task else TASKS:
        if not args.select_only:
            train(task, args.base, args.epochs, args.imgsz, args.batch, args.device, args.workers)
        select(task, args.base, args.imgsz, args.device)


if __name__ == "__main__":
    main()
