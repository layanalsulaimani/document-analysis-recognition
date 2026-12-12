"""Create the demo images: receipts from CORD v2 and pages of MNIST test digits."""
import itertools
import json

import cv2
import numpy as np

import digits
import evaluate_ocr

# Receipts from the 80 that were not used for tuning, saved unmodified.
truth = {}
for index, (image, words) in enumerate(itertools.islice(evaluate_ocr.load_cord(), 20, 32), 20):
    name = f"receipt_{index:03d}.jpg"
    cv2.imwrite(f"data/cord_sample/{name}", image)
    truth[name] = words
with open("data/cord_sample/ground_truth.json", "w") as f:
    json.dump(truth, f, indent=1)

images, _ = digits.load_mnist("data/mnist/mnist-test.parquet")
rng = np.random.default_rng(1)
for page_number in (1, 2, 3):
    page = np.full((420, 900), 255, np.uint8)
    for row in range(2):
        for column in range(6):
            digit = cv2.resize(images[rng.integers(len(images))], (112, 112),
                               interpolation=cv2.INTER_CUBIC)
            x, y = 40 + column * 140 + rng.integers(-8, 9), 50 + row * 200 + rng.integers(-15, 16)
            page[y:y + 112, x:x + 112] = 255 - digit
    shade = np.linspace(1.0, 0.72, 900)  # uneven light, like a phone photo
    cv2.imwrite(f"samples/digits_page{page_number}.png", (page * shade).astype(np.uint8))
