from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DATASET = ROOT / "data" / "IF4073-Tugas4-Dataset"
TASKS = {
    "rock-paper-scissors": "Batu, gunting, dan kertas",
    "playing-cards": "Kartu remi",
}
METHODS = {
    "classic": "Klasik (HOG + SVM)",
    "yolo": "YOLO",
}


@dataclass
class Features:
    groups: tuple
    preview: np.ndarray
    caption: str
    stages: dict = field(default_factory=dict)

    def vector(self, groups):
        return np.concatenate([self.groups[group] for group in groups])


@dataclass
class Prediction:
    label: str | None
    preview: np.ndarray
    caption: str
    milliseconds: float
    stages: dict = field(default_factory=dict)


def read_image(path):
    try:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(f"Citra tidak dapat dibaca: {path.name}") from error
    if image is None:
        raise ValueError(f"Citra tidak dapat dibaca: {path.name}")
    return image


def write_png(path, image):
    try:
        success, encoded = cv2.imencode(".png", image)
    except cv2.error as error:
        raise OSError(str(error)) from error
    if not success:
        raise OSError(f"Citra tidak dapat disimpan: {path.name}")
    path.write_bytes(encoded.tobytes())


def to_pil_image(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image)


def scale_image(image, limit):
    height, width = image.shape[:2]
    scale = limit / max(height, width)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def square_image(image, size):
    height, width = image.shape[:2]
    scale = size / max(height, width)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    top, left = (size - height) // 2, (size - width) // 2
    return cv2.copyMakeBorder(
        image, top, size - height - top, left, size - width - left,
        cv2.BORDER_REPLICATE,
    )


def hog_descriptor(size):
    return cv2.HOGDescriptor(size, (16, 16), (8, 8), (8, 8), 9)


GESTURE_HOG = hog_descriptor((64, 64))
CARD_HOG = hog_descriptor((64, 96))
CORNER_HOG = hog_descriptor((32, 48))
HOG_BY_SHAPE = {
    descriptor.winSize[::-1]: descriptor
    for descriptor in (GESTURE_HOG, CARD_HOG, CORNER_HOG)
}
ELLIPSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
LARGE_ELLIPSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def hog(image, descriptor):
    vector = descriptor.compute(image).ravel()
    return vector / max(np.linalg.norm(vector), 1e-8)


def hog_view(image, descriptor):
    gradients, bins = descriptor.computeGradient(image, None, None)
    height, width = image.shape
    values = np.zeros((height // 8, width // 8, 9), dtype=np.float32)
    y, x = np.indices(image.shape)
    np.add.at(values, (y[..., None] // 8, x[..., None] // 8, bins), gradients)
    canvas = cv2.resize(image // 4, (width * 4, height * 4), interpolation=cv2.INTER_NEAREST)
    maximum = max(float(values.max()), 1e-8)
    for row, col, index in np.ndindex(values.shape):
        strength = values[row, col, index] / maximum
        if strength < 0.05:
            continue
        angle = (index + 0.5) * np.pi / 9
        center = np.array([col * 32 + 16, row * 32 + 16])
        delta = np.rint(14 * strength ** 0.5 * np.array([np.cos(angle), np.sin(angle)])).astype(int)
        cv2.line(canvas, tuple(center - delta), tuple(center + delta), round(95 + 160 * strength), 1, cv2.LINE_AA)
    return canvas


def gesture_features(image):
    image = scale_image(image, 480)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycc, (28, 131, 72), (255, 180, 133))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ELLIPSE)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ELLIPSE, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    crop, silhouette = gray, mask
    preview = image.copy()
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) >= 0.012 * width * height:
            x, y, w, h = cv2.boundingRect(contour)
            margin = round(0.12 * max(w, h))
            left, top = max(x - margin, 0), max(y - margin, 0)
            right, bottom = min(x + w + margin, width), min(y + h + margin, height)
            crop = gray[top:bottom, left:right]
            component = np.zeros_like(mask)
            cv2.drawContours(component, [contour], -1, 255, cv2.FILLED)
            silhouette = component[top:bottom, left:right]
            cv2.drawContours(preview, [contour], -1, (25, 230, 120), 2)
    inputs = [square_image(view, 64) for view in (gray, crop, silhouette)]
    groups = tuple(hog(view, GESTURE_HOG) for view in inputs)
    return Features(groups, preview, "Kontur segmentasi warna kulit", {
        "Grayscale": gray, "Mask kulit": mask,
        "Masukan HOG citra penuh": inputs[0], "Masukan HOG area kulit": inputs[1],
        "Masukan HOG siluet": inputs[2],
    })


def card_candidates(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum = mask.size * 0.018
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < minimum:
            continue
        _, (w, h), _ = rect = cv2.minAreaRect(contour)
        if min(w, h) == 0:
            continue
        ratio, fill = min(w, h) / max(w, h), area / (w * h)
        if 0.45 <= ratio <= 0.88 and fill >= 0.72:
            quad = cv2.boxPoints(rect)
            score = 2 * fill - 2.3 * abs(ratio - 0.667) + 0.35 * np.sqrt(area / mask.size)
            yield score, quad


def local_std(gray, size):
    gray = gray.astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (size, size))
    return np.sqrt(np.maximum(cv2.boxFilter(gray * gray, -1, (size, size)) - mean * mean, 0))


def smooth_mask(smooth, mask):
    """Close the pips, fill the picture of face cards, then cut thin leaks into the background."""
    mask = cv2.morphologyEx(np.uint8(smooth & mask) * 255, cv2.MORPH_OPEN, ELLIPSE)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, LARGE_ELLIPSE, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, LARGE_ELLIPSE)


def locate_card(image, gray):
    blue, green, red = cv2.split(image)
    spread = cv2.max(cv2.max(blue, green), red) - cv2.min(cv2.min(blue, green), red)
    masks = [cv2.morphologyEx(np.uint8((spread <= 4) & (gray >= 65)) * 255, cv2.MORPH_CLOSE, ELLIPSE)]
    # The card face is smoother than every background; the thresholds were chosen on the valid split
    neutral = spread <= 40
    fine, coarse = local_std(gray, 3), local_std(gray, 7)
    p70, p85 = np.percentile(gray, (70, 85))
    for std, limit, level in ((fine, 4, p70), (fine, 8, p85), (coarse, 12, p70), (coarse, 5, 90)):
        masks.append(smooth_mask(std < limit, neutral & (gray >= level)))
    candidates = [match for mask in masks for match in card_candidates(mask)]
    if candidates:
        return max(candidates, key=lambda match: match[0] + card_border_score(image, match[1]))[1]
    return None


def card_border_score(image, quad):
    height, width = image.shape[:2]
    fraction = np.linspace(0.13, 0.87, 18, dtype=np.float32)[None, :, None]
    points = quad[:, None, :] + fraction * (np.roll(quad, -1, axis=0) - quad)[:, None, :]
    normal = quad.mean(axis=0) - points
    normal *= 5 / np.linalg.norm(normal, axis=2, keepdims=True)
    inside = np.rint(points + normal).astype(int)
    outside = np.rint(points - normal).astype(int)
    clips = np.array([width - 1, height - 1])
    inside, outside = np.clip(inside, 0, clips), np.clip(outside, 0, clips)
    ink = image[inside[:, :, 1], inside[:, :, 0]].astype(np.int16)
    background = image[outside[:, :, 1], outside[:, :, 0]].astype(np.int16)
    difference = np.abs(ink - background).mean(axis=2)
    neutral = (ink.max(axis=2) - ink.min(axis=2) < 27) & (ink.mean(axis=2) >= 65)
    return 0.35 * neutral.mean() + 0.8 * ((difference > 12) & neutral).mean()


def warp_card(image, quad):
    edge_lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    if edge_lengths[0] + edge_lengths[2] > edge_lengths[1] + edge_lengths[3]:
        quad = np.roll(quad, -1, axis=0)
    target = np.float32([(0, 0), (127, 0), (127, 191), (0, 191)])
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(image, matrix, (128, 192), borderMode=cv2.BORDER_REPLICATE)


def card_features(image):
    image = scale_image(image, 560)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quad = locate_card(image, gray)
    if quad is None:
        return Features((), gray, "Batas kartu tidak ditemukan", {"Grayscale": gray})
    outline = image.copy()
    cv2.polylines(outline, [np.rint(quad).astype(np.int32)], True, (25, 230, 120), 2)
    card = warp_card(image, quad)
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    reverse = cv2.rotate(gray, cv2.ROTATE_180)
    full_inputs = [
        cv2.resize(view[5:-5, 4:-4], (64, 96), interpolation=cv2.INTER_AREA)
        for view in (gray, reverse)
    ]
    corner_inputs = [
        cv2.resize(view[5:52, 4:34], (32, 48))
        for view in (gray, reverse)
    ]
    blue, _, red = [channel.astype(np.int16) for channel in cv2.split(card[8:-8, 8:-8])]
    full = [hog(view, CARD_HOG) for view in full_inputs]
    corners = [hog(view, CORNER_HOG) for view in corner_inputs]
    red_mask = red - blue > 30
    red_fraction = np.mean(red_mask)
    color = np.float32([min(red_fraction * 8, 1)])
    groups = ((full[0] + full[1]) / 2, (corners[0] + corners[1]) / 2, color)
    return Features(groups, card, "Kartu setelah koreksi orientasi", {
        "Kontur kartu": outline, "Grayscale kartu": gray,
        "Masukan HOG kartu": full_inputs[0], "Masukan HOG kartu 180°": full_inputs[1],
        "Masukan HOG sudut pertama": corner_inputs[0],
        "Masukan HOG sudut kedua": corner_inputs[1],
        "Mask merah": red_mask.astype(np.uint8) * 255,
    })


EXTRACTORS = {
    "rock-paper-scissors": gesture_features,
    "playing-cards": card_features,
}


def load_model(task, method="classic"):
    if method == "classic":
        return joblib.load(MODELS / f"{task}.joblib")
    weights, settings = MODELS / f"{task}-yolo.pt", MODELS / f"{task}-yolo.json"
    for path in (weights, settings):
        if not path.exists():
            raise FileNotFoundError(path)
    from ultralytics import YOLO

    model = {"method": "yolo", "detector": YOLO(weights), **json.loads(settings.read_text(encoding="utf-8"))}
    # The first call initialises the backend, so it is kept out of every timing
    model["detector"].predict(np.zeros((model["imgsz"], model["imgsz"], 3), np.uint8), verbose=False)
    return model


_load_cached_model = lru_cache(load_model)


def predict_yolo(model, image):
    start = perf_counter()
    result = model["detector"].predict(
        image, conf=model["conf"], iou=model["iou"], imgsz=model["imgsz"], verbose=False
    )[0]
    boxes = result.boxes
    label = None
    if len(boxes):
        best = int(boxes.conf.argmax())
        label = result.names[int(boxes.cls[best])]
        caption = f"Deteksi YOLO ({len(boxes)} kotak, confidence {float(boxes.conf[best]):.2f})"
    else:
        caption = "Tidak ada deteksi di atas confidence threshold"
    milliseconds = (perf_counter() - start) * 1000
    return Prediction(label, result.plot(), caption, milliseconds)


def predict(task, model, image):
    if model.get("method") == "yolo":
        return predict_yolo(model, image)
    start = perf_counter()
    features = EXTRACTORS[task](image)
    label = None
    if features.groups:
        vector = features.vector(model["groups"])
        label = str(model["classifier"].predict(vector.reshape(1, -1))[0])
    return Prediction(label, features.preview, features.caption, (perf_counter() - start) * 1000, features.stages)


def recognize(task, image, method="classic"):
    """Run a saved model and include all intermediate previews."""
    try:
        prediction = predict(task, _load_cached_model(task, method), image)
        stages = {prediction.caption: prediction.preview}
        for name, view in prediction.stages.items():
            stages[name] = view
            if name.startswith("Masukan HOG"):
                stages[name.replace("Masukan", "Visualisasi", 1)] = hog_view(view, HOG_BY_SHAPE[view.shape])
    except cv2.error as error:
        raise ValueError(str(error)) from error
    prediction.stages = stages
    return prediction
