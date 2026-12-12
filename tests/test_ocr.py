import cv2
import numpy as np
import ocr


def text_image():
    img = np.full((120, 600, 3), 255, np.uint8)
    cv2.putText(img, "TOTAL 45000", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    return img


def test_reads_printed_text():
    result = ocr.read_text(text_image())
    assert "TOTAL" in result.text and "45000" in result.text
    assert len(result.boxes) >= 2


def test_preprocessing_returns_single_channel_image():
    assert ocr.preprocess(text_image()).ndim == 2


def test_word_recall_counts_each_word_once():
    assert ocr.word_recall("TOTAL 45,000", ["total", "45,000", "cash"]) == 2 / 3
    assert ocr.word_recall("tea", ["tea", "tea"]) == 0.5
