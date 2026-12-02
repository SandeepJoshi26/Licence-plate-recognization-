"""Streamlit demo for License Plate Recognition.

Upload a car/plate image, or use one of the built-in samples.
Shows the original image, the detected plate crop, the annotated
image (plate + character boxes), and the recognised text with
per-character confidence.

Run:  streamlit run app.py   (from the project root)
"""
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.pipeline import recognize_plate

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

st.set_page_config(page_title="License Plate Recognition", layout="wide")
st.title("🚗 License Plate Recognition")
st.write(
    "Three stages, as in the Medium article: **(1)** detect the plate, "
    "**(2)** segment the characters, **(3)** recognise them with an SVC "
    "trained on synthetic 20×20 character images."
)

expected = {}
expected_path = SAMPLES_DIR / "expected.json"
if expected_path.exists():
    expected = json.loads(expected_path.read_text())

sample_files = sorted(SAMPLES_DIR.glob("*.png"))
mode = st.radio("Image source", ["Built-in sample", "Upload your own"], horizontal=True)

image = None
expected_text = None
if mode == "Built-in sample" and sample_files:
    choice = st.selectbox("Choose a sample", [p.name for p in sample_files])
    path = SAMPLES_DIR / choice
    image = cv2.imread(str(path))
    expected_text = expected.get(choice)
else:
    uploaded = st.file_uploader("Upload a car or plate photo (jpg/png)",
                                type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8),
                             cv2.IMREAD_COLOR)

if image is not None:
    with st.spinner("Detecting plate…"):
        result = recognize_plate(image)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width=True)
    with col2:
        st.subheader("Detected plate + characters")
        st.image(cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB),
                 use_column_width=True)

    if result["plate_bbox"] is None:
        st.warning("No license plate detected in this image. Try a clearer, "
                   "front-facing photo with a white rectangular plate.")
    else:
        st.subheader("Recognised plate")
        st.markdown(f"## `{result['text'] or '(no characters recognised)'}`")
        if expected_text:
            if result["text"] == expected_text:
                st.success(f"✅ Correct — expected `{expected_text}`")
            else:
                st.info(f"Expected `{expected_text}`")
        if result["confidences"]:
            st.write("Per-character confidence:")
            st.write({ch: f"{c:.2f}" for ch, c in
                      zip(result["text"], result["confidences"])})
            st.write(f"Mean confidence: "
                     f"{sum(result['confidences']) / len(result['confidences']):.2f}")
        if result["plate_crop"] is not None:
            st.subheader("Plate crop")
            st.image(cv2.cvtColor(result["plate_crop"], cv2.COLOR_BGR2RGB),
                     width=400)
else:
    st.info("Pick a sample or upload an image to start.")
