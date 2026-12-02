"""Full LPR pipeline: detect plate -> segment characters -> recognise.

    image -> detect_plate() -> crop -> segment_characters()
          -> SVC predict -> plate text + confidences + annotated image

Usage:
    from src.pipeline import recognize_plate
    result = recognize_plate("data/samples/sample1.png")
    print(result["text"])   # e.g. "ABC1234"
"""
from pathlib import Path

import cv2
import numpy as np

from src.detect import detect_plate, crop_plate
from src.segment import segment_characters
from src.recognize import load_model, recognize_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def recognize_plate(image_input, model=None):
    """image_input: file path or BGR numpy array.

    Returns a dict with keys: text, confidences, plate_bbox,
    char_bboxes (in full-image coords), plate_crop, annotated (BGR).
    """
    if isinstance(image_input, (str, Path)):
        image = cv2.imread(str(image_input))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_input}")
    else:
        image = image_input

    if model is None:
        model, _ = load_model()

    bbox = detect_plate(image)
    result = {"text": "", "confidences": [], "plate_bbox": bbox,
              "char_bboxes": [], "plate_crop": None, "annotated": image.copy()}
    if bbox is None:
        return result

    x, y, w, h = bbox
    # pad=0: even a couple of pixels of car body around the plate would
    # merge with the plate border in the thresholded image (see segment.py)
    plate_crop = crop_plate(image, bbox, pad=0)
    result["plate_crop"] = plate_crop

    chars = segment_characters(plate_crop)
    if not chars:
        return result
    text, confidences = recognize_features([c["feature"] for c in chars], model)
    result["text"] = text
    result["confidences"] = confidences
    # segment.py insets the crop by 4 px to strip the plate border
    result["char_bboxes"] = [
        (x + 4 + c["bbox"][0], y + 4 + c["bbox"][1], c["bbox"][2], c["bbox"][3])
        for c in chars
    ]

    # Annotated image: green box around the plate, blue around each char.
    annotated = image.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
    for (cx, cy, cw, ch) in result["char_bboxes"]:
        cv2.rectangle(annotated, (cx, cy), (cx + cw, cy + ch), (255, 0, 0), 2)
    if text:
        cv2.putText(annotated, text, (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    result["annotated"] = annotated
    return result
