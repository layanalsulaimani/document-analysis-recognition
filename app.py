"""Live demo: streamlit run app.py"""
import pathlib

import cv2
import numpy as np
import streamlit as st

import digits
import ocr

ROOT = pathlib.Path(__file__).parent


@st.cache_resource
def digit_model():
    return digits.load_model(ROOT / "models" / "digit_cnn.pt")


def choose_image(folder, key, start=0):
    upload = st.file_uploader("Upload a photo", type=["png", "jpg", "jpeg"], key=key + "up")
    samples = sorted(p for p in (ROOT / folder).iterdir() if p.suffix in (".png", ".jpg"))
    sample = st.selectbox("or pick a sample", samples, index=start,
                          format_func=lambda p: p.name, key=key)
    data = upload.getvalue() if upload else sample.read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def before_after(before, after):
    left, right = st.columns(2)
    left.image(before, channels="BGR", caption="Before", use_container_width=True)
    right.image(after, channels="BGR", caption="After", use_container_width=True)


st.set_page_config(page_title="Document Analysis and Recognition", layout="wide")
st.title("Document Analysis and Recognition")
text_tab, digit_tab = st.tabs(["1. Text extraction (OCR)", "2. Handwritten digits"])

with text_tab:
    image = choose_image("data/cord_sample", "ocr", start=3)
    if image is None:
        st.error("That file is not a readable image.")
    else:
        result = ocr.read_text(image)
        before_after(image, result.annotated)
        st.subheader(f"Extracted text ({len(result.boxes)} words)")
        st.code(result.text or "No text found", language=None)
        st.download_button("Download text", result.text, "extracted.txt")

with digit_tab:
    image = choose_image("samples", "digits")
    if image is None:
        st.error("That file is not a readable image.")
    else:
        annotated, table = digits.recognize(image, digit_model())
        before_after(image, annotated)
        st.subheader("Data entry")
        st.code("".join(str(d) for d in table["digit"]) or "No digits found", language=None)
        st.dataframe(table, hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False), "digits.csv")
