# Document Analysis and Recognition

Final project for BSCS 4388 Computer Vision. Two ideas from the "Document Analysis and Recognition" topic.

| Idea | What it does | Method |
|---|---|---|
| Text extraction (OCR) | Reads the text on a photo of a receipt or document | OpenCV cleanup, then Tesseract |
| Handwritten digit recognition | Turns a photo of handwritten digits into a CSV for data entry | OpenCV contours, then a small CNN |

## Run it (macOS)

```bash
brew install tesseract
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## How it works

**OCR:** grayscale, crop to the largest bright region (the paper), resize to 1000 px wide, divide by a blurred background to remove shadows, then Tesseract (`--psm 4`).

**Digits:** remove uneven lighting, threshold, find contours, sort them in reading order, resize each to MNIST's 28 x 28 format, classify with a CNN (two convolution layers, two dense layers).

## Results

| Test | Result |
|---|---|
| Digit CNN on the 10,000 MNIST test images | 99.17% accuracy |
| OCR word recall on 80 CORD receipts, without cleanup | 43.5% |
| OCR word recall on 80 CORD receipts, with OpenCV cleanup | 53.0% |

The OCR settings were chosen on test receipts 0-19 and scored on receipts 20-99. CORD labels only items and totals, so recall is the share of those labelled words found.

## Limitations

- Crumpled, faint or strongly coloured receipts can produce little or no text.
- Digits that touch each other are read as one.
- The digit model knows digits only, not letters or signs.
- MNIST accuracy is measured on clean 28 x 28 images; photos of real handwriting will do worse.

## Files

| Path | Contents |
|---|---|
| `app.py` | Web demo |
| `ocr.py`, `digits.py` | The two ideas |
| `train_digits.py`, `evaluate_ocr.py`, `prepare_samples.py` | Training, scoring and sample creation |
| `data/mnist/` | MNIST as published on Hugging Face |
| `data/cord_sample/` | 12 unmodified CORD v2 receipts with their labelled words |
| `samples/` | Digit pages composed from MNIST test images |
| `screenshots/` | Before and after images and a demo recording |

Training reads `data/mnist/`. To rerun OCR scoring, download the CORD v2 test parquet file from the Hugging Face page in `DATA_SOURCES.txt` and save it as `data/downloads/cord-test.parquet`.

## Data credits

See `DATA_SOURCES.txt`. CORD v2 images are (c) NAVER CLOVA, shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
