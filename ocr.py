"""Idea 1: OCR for extracting text from images and documents.

OpenCV cleans the photo; Tesseract reads it.
"""
import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

CONFIG = "--oem 1 --psm 4"  # LSTM engine, one column of lines


@dataclass
class Result:
    text: str
    boxes: list
    cleaned: np.ndarray
    annotated: np.ndarray


def crop_to_paper(gray):
    """Keep the largest bright region (the page), dropping the table or hand around it."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < 0.15 * gray.size:
        return gray
    return gray[y:y + h, x:x + w]


def preprocess(image):
    """Grayscale, crop to the page, resize to 1000 px wide and remove shadows."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = crop_to_paper(gray)
    scale = 1000 / gray.shape[1]
    gray = cv2.resize(gray, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=25)
    return cv2.divide(gray, background, scale=255)


def read_text(image):
    cleaned = preprocess(image)
    data = pytesseract.image_to_data(cleaned, config=CONFIG,
                                     output_type=pytesseract.Output.DICT)
    annotated = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
    boxes, lines = [], {}
    for i, word in enumerate(data["text"]):
        if not word.strip() or float(data["conf"][i]) < 30:
            continue
        x, y, w, h = (data[key][i] for key in ("left", "top", "width", "height"))
        boxes.append((x, y, w, h))
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 160, 0), 2)
    text = "\n".join(" ".join(words) for words in lines.values())
    return Result(text, boxes, cleaned, annotated)


def normalise(word):
    return re.sub(r"[^0-9a-z]", "", word.lower())


def word_recall(predicted_text, true_words):
    """Fraction of the labelled words that appear in the OCR output."""
    truth = Counter(w for w in map(normalise, true_words) if w)
    if not truth:
        return 0.0
    found = Counter(map(normalise, predicted_text.split()))
    return sum((truth & found).values()) / sum(truth.values())
