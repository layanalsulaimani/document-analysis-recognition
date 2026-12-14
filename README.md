# Document Analysis and Recognition

BSCS 4388 Computer Vision final project, with two parts:

1. **Text extraction:** reads the text on a receipt photo (OpenCV + Tesseract). Word recall on 80 test receipts: 53%.
2. **Handwritten digits:** turns a photo of digits into a CSV (OpenCV + our own CNN). Accuracy on MNIST test images: 99.17%.

## Run

```bash
brew install tesseract
pip install -r requirements.txt
streamlit run app.py
```

## Datasets

- [MNIST](https://huggingface.co/datasets/ylecun/mnist) (MIT)
- [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) by NAVER CLOVA ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); 12 unmodified receipts are in `data/cord_sample/`
