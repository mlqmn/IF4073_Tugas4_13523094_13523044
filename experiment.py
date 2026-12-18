import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from uuid import uuid4

import cv2
import joblib
from joblib import Parallel, delayed
import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits
import yaml

from recognition import DATASET, EXTRACTORS, METHODS, MODELS, ROOT, TASKS, load_model, predict, read_image, to_pil_image


PER_CLASS = {
    "rock-paper-scissors": {"train": 161, "valid": 46, "test": 23},
    "playing-cards": {"train": 70, "valid": 20, "test": 10},
}
LABELS = {
    "rock-paper-scissors": {"paper", "rock", "scissors"},
    "playing-cards": {f"{rank}{suit}" for rank in ("A", *range(2, 11), "J", "Q", "K")
                      for suit in "CDHS"},
}
FEATURE_GROUPS = {
    "rock-paper-scissors": [(0,), (1, 2), (0, 1), (0, 1, 2)],
    "playing-cards": [(0, 2), (1, 2), (0, 1, 2)],
}
FAIL = "gagal"


def load_split(root, task, split):
    directory = root / task
    with (directory / "data.yaml").open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    labels = data["names"]
    if isinstance(labels, dict):
        labels = [labels[index] for index in range(len(labels))]
    if set(labels) != LABELS[task] or len(labels) != len(LABELS[task]):
        raise ValueError(f"Pemetaan kelas tidak sesuai: {directory / 'data.yaml'}")
    images = directory / data["val" if split == "valid" else split]
    annotations = images.with_name("labels")
    rows = []
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        fields = (annotations / f"{path.stem}.txt").read_text(encoding="utf-8").split()
        if len(fields) != 5 or not 0 <= int(fields[0]) < len(labels):
            raise ValueError(f"Anotasi tidak sesuai: {path.name}")
        rows.append((path, labels[int(fields[0])]))
    if Counter(label for _, label in rows) != dict.fromkeys(labels, PER_CLASS[task][split]):
        raise ValueError(f"Jumlah citra per kelas tidak sesuai pada {images}")
    return labels, rows


def extract_image(task, path, augment):
    cv2.setNumThreads(1)
    image = read_image(path)
    variants = (image, cv2.flip(image, 1)) if augment else (image,)
    return [EXTRACTORS[task](variant).groups for variant in variants]


def extract_split(task, rows, augment=False):
    results = Parallel(n_jobs=-1, batch_size=4)(
        delayed(extract_image)(task, path, augment) for path, _ in rows
    )
    vectors, labels = [], []
    for (_, label), groups in zip(rows, results):
        vectors.extend(groups)
        labels.extend([label] * len(groups))
    return vectors, np.array(labels)


def feature_matrix(vectors, groups):
    return np.stack([np.concatenate([row[index] for index in groups]) for row in vectors])


def train(root, task):
    labels, train_rows = load_split(root, task, "train")
    _, valid_rows = load_split(root, task, "valid")
    gesture = task == "rock-paper-scissors"
    print(f"{task} | Ekstraksi fitur train dan valid", flush=True)
    train_vectors, train_labels = extract_split(task, train_rows, augment=gesture)
    valid_vectors, valid_labels = extract_split(task, valid_rows)
    train_mask, valid_mask = [np.array([bool(row) for row in vectors])
                              for vectors in (train_vectors, valid_vectors)]
    if set(train_labels[train_mask]) != set(labels) or not valid_mask.any():
        raise ValueError(f"Fitur yang ditemukan tidak mencukupi untuk {task}")
    print(f"ROI ditemukan: train {train_mask.sum()}/{len(train_mask)}, "
          f"valid {valid_mask.sum()}/{len(valid_mask)}", flush=True)
    train_vectors = [row for row in train_vectors if row]
    valid_vectors = [row for row in valid_vectors if row]
    best, best_score = None, (-1, -1)
    for groups in FEATURE_GROUPS[task]:
        train_x, valid_x = [feature_matrix(vectors, groups)
                            for vectors in (train_vectors, valid_vectors)]
        classifiers = [LinearSVC(C=c, dual="auto", random_state=0, max_iter=6000)
                       for c in (0.25, 2.0)]
        classifiers += [SVC(C=c, gamma="scale") for c in (2.0, 8.0)]
        for classifier in classifiers:
            classifier.fit(train_x, train_labels[train_mask])
            predictions = np.full(valid_labels.shape, FAIL, dtype=object)
            predictions[valid_mask] = classifier.predict(valid_x)
            score = (accuracy_score(valid_labels, predictions),
                     f1_score(valid_labels, predictions, labels=labels, average="macro", zero_division=0))
            print(f"{groups} {type(classifier).__name__} C={classifier.C:g} | "
                  f"accuracy={score[0]:.4f} F1={score[1]:.4f}", flush=True)
            if score > best_score:
                best_score = score
                best = {"groups": groups, "labels": labels, "classifier": classifier,
                        "validation_accuracy": score[0], "validation_macro_f1": score[1]}
    MODELS.mkdir(exist_ok=True)
    temporary = MODELS / f".{task}-{uuid4().hex}.joblib"
    try:
        joblib.dump(best, temporary, compress=3)
        temporary.replace(MODELS / f"{task}.joblib")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{task} | Model terpilih: {type(best['classifier']).__name__}, "
          f"fitur {best['groups']}, C={best['classifier'].C:g}", flush=True)


def write_sample(path, image, prediction, true_label):
    canvas = Image.new("RGB", (720, 354), "#f2f4f7")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), f"Kelas acuan {true_label}  |  Prediksi {prediction.label or FAIL}  |  "
              f"{prediction.milliseconds:.2f} ms", fill="#152238")
    for index, (matrix, title) in enumerate(((image, "Citra masukan"),
                                             (prediction.preview, prediction.caption))):
        view = to_pil_image(matrix)
        view.thumbnail((336, 292))
        x = 12 + index * 355
        canvas.paste(view, (x + (336 - view.width) // 2, 32 + (292 - view.height) // 2))
        draw.text((x, 334), title, fill="#152238")
    canvas.save(path, quality=90)


def evaluate(root, task, output, method):
    split = "test"
    labels, rows = load_split(root, task, split)
    model = load_model(task, method)
    output = output / method / task
    output.mkdir(parents=True, exist_ok=True)
    samples = output / "examples"
    samples.mkdir(exist_ok=True)
    for stale in samples.glob("*.jpg"):
        stale.unlink()
    seen = {"benar": set(), "salah": set(), "gagal": set()}
    records = []
    print(f"{task} | Evaluasi {len(rows)} citra {split}", flush=True)
    for path, truth in rows:
        image = read_image(path)
        result = predict(task, model, image)
        label = result.label or FAIL
        records.append((path.name, truth, label, result.milliseconds))
        kind = "benar" if truth == label else FAIL if label == FAIL else "salah"
        pair = (truth, label)
        if len(seen[kind]) < 4 and pair not in seen[kind]:
            seen[kind].add(pair)
            write_sample(samples / f"{kind}_{truth}_{label}_{path.stem}.jpg", image, result, truth)
    _, truth, predicted, times = zip(*records)
    headers = [*labels, FAIL]
    matrix = confusion_matrix(truth, predicted, labels=headers)[:len(labels)]
    with (output / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["aktual/prediksi", *headers])
        writer.writerows([label, *row] for label, row in zip(labels, matrix))
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "aktual", "prediksi", "waktu_ms"])
        writer.writerows(records)
    metrics = {
        "method": method,
        "split": split,
        "images": len(rows),
        "correct": sum(actual == guess for actual, guess in zip(truth, predicted)),
        "failed": predicted.count(FAIL),
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=labels, average="macro", zero_division=0),
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
    }
    if method == "yolo":
        detection = model["detector"].val(
            data=str(root / task / "data.yaml"), split="test", imgsz=model["imgsz"], iou=model["iou"],
            project=str(output), name="val", exist_ok=True, verbose=False,
        )
        metrics.update(conf=model["conf"], iou=model["iou"],
                       mAP50=float(detection.box.map50), mAP50_95=float(detection.box.map))
    encoded = json.dumps(metrics, indent=2)
    (output / "metrics.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--method", choices=METHODS, default="classic")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    # Same OpenCV threading as the GUI, so the reported times match what the user sees
    cv2.setNumThreads(1)
    for task in [args.task] if args.task else TASKS:
        if args.action == "train":
            with threadpool_limits(limits=1):
                train(args.dataset, task)
        else:
            evaluate(args.dataset, task, args.output, args.method)


if __name__ == "__main__":
    main()
