import cv2
import numpy as np
import digits


def page_with_boxes():
    """White page with dark blobs: two on the first row, one on the second."""
    page = np.full((300, 400), 255, np.uint8)
    for x, y in [(250, 40), (50, 50), (100, 200)]:
        cv2.rectangle(page, (x, y), (x + 20, y + 60), 0, -1)
    return page


def test_finds_digits_in_reading_order():
    boxes = [box for box, _ in digits.find_digits(page_with_boxes())]
    assert [(x // 50, y // 100) for x, y, w, h in boxes] == [(1, 0), (5, 0), (2, 2)]


def test_each_crop_looks_like_an_mnist_image():
    for _, crop in digits.find_digits(page_with_boxes()):
        assert crop.shape == (28, 28)
        assert crop[0, 0] == 0 and crop.max() == 255


def test_blank_page_has_no_digits():
    assert digits.find_digits(np.full((200, 200), 255, np.uint8)) == []


def test_trained_model_reads_mnist_test_digits():
    images, labels = digits.load_mnist("data/mnist/mnist-test.parquet")
    model = digits.load_model("models/digit_cnn.pt")
    predicted, _ = digits.classify(model, images[:1000])
    assert (predicted == labels[:1000]).mean() > 0.98
