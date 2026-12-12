"""Idea 2: handwritten digit recognition for automated data entry.

OpenCV finds each digit on a photo; a small CNN trained on MNIST reads it.
"""
import io

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def load_mnist(path):
    """Return (images N x 28 x 28 uint8, labels N) from a Hugging Face parquet file."""
    table = pd.read_parquet(path)
    images = np.stack([
        cv2.imdecode(np.frombuffer(item["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
        for item in table["image"]
    ])
    return images, table["label"].to_numpy()


def load_model(path):
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def classify(model, crops):
    """Return (predicted digits, confidence) for a stack of 28 x 28 images."""
    x = torch.from_numpy(np.asarray(crops, np.float32) / 255.0).unsqueeze(1)
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)
    confidence, digit = probabilities.max(dim=1)
    return digit.numpy(), confidence.numpy()


def binarize(image):
    """White ink on black background, with shadows and uneven light removed."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(gray.shape) / 30)
    flat = cv2.divide(gray, background, scale=255)
    flat = cv2.GaussianBlur(flat, (3, 3), 0)
    threshold, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Never treat near-white paper noise as ink.
    _, ink = cv2.threshold(flat, min(threshold, 200), 255, cv2.THRESH_BINARY_INV)
    return cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def to_mnist_format(crop):
    """Scale to fit 20 x 20 and centre by mass in 28 x 28, as MNIST was built."""
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    small = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    y, x = (28 - small.shape[0]) // 2, (28 - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    m = cv2.moments(canvas)
    if m["m00"]:
        shift = np.float32([[1, 0, 14 - m["m10"] / m["m00"]],
                            [0, 1, 14 - m["m01"] / m["m00"]]])
        canvas = cv2.warpAffine(canvas, shift, (28, 28))
    peak = canvas.max()
    return cv2.convertScaleAbs(canvas, alpha=255.0 / peak) if peak else canvas


def reading_order(boxes):
    """Sort boxes into rows from top to bottom, then left to right."""
    rows = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3] / 2):
        centre = box[1] + box[3] / 2
        if rows and centre < rows[-1][0][1] + rows[-1][0][3]:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row)]


def find_digits(image):
    """Return [(bounding box, 28 x 28 crop)] in reading order."""
    ink = binarize(image)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    if not boxes:
        return []
    tallest = max(h for _, _, _, h in boxes)
    boxes = [b for b in boxes if b[3] >= max(10, 0.3 * tallest)]  # drop specks
    return [((x, y, w, h), to_mnist_format(ink[y:y + h, x:x + w]))
            for x, y, w, h in reading_order(boxes)]


def recognize(image, model):
    """Return (annotated BGR image, table of digits)."""
    found = find_digits(image)
    annotated = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if not found:
        return annotated, pd.DataFrame(columns=["position", "digit", "confidence"])
    values, confidence = classify(model, [crop for _, crop in found])
    size = max(annotated.shape[:2]) / 1000
    for ((x, y, w, h), _), value, score in zip(found, values, confidence):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 160, 0), max(2, round(2 * size)))
        cv2.putText(annotated, str(value), (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.8, size), (0, 0, 220), max(2, round(2 * size)))
    table = pd.DataFrame({"position": range(1, len(found) + 1), "digit": values,
                          "confidence": np.round(confidence, 3)})
    return annotated, table
