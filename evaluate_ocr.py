"""Measure OCR word recall on CORD v2 test receipts.

Receipts 0-19 were used to choose the settings; 20-99 are reported.
CORD labels only the items and totals, so the score is the share of those
labelled words that the OCR output contains.
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
import pytesseract

import ocr


def load_cord(path="data/downloads/cord-test.parquet"):
    for _, row in pd.read_parquet(path).iterrows():
        image = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        lines = json.loads(row["ground_truth"])["valid_line"]
        yield image, [word["text"] for line in lines for word in line["words"]]


def main(first=20, last=100):
    plain, cleaned = [], []
    for index, (image, words) in enumerate(load_cord()):
        if not first <= index < last:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        plain.append(ocr.word_recall(
            pytesseract.image_to_string(gray, config=ocr.CONFIG), words))
        cleaned.append(ocr.word_recall(ocr.read_text(image).text, words))
    results = {"receipts": len(plain), "first": first,
               "recall_without_cleanup": round(float(np.mean(plain)), 4),
               "recall_with_cleanup": round(float(np.mean(cleaned)), 4)}
    print(results)
    if first >= 20:
        with open("models/ocr_results.json", "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
