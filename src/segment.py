"""Stage 2: character segmentation.

Given the cropped plate, threshold it (black text on white -> invert so
characters are white on black), run connected-component analysis, and
keep the components that look like characters:
  - height 35-95% of the plate height
  - width 3-20% of the plate width (narrow '1' is allowed, wide blobs are not)
  - not touching the plate border
Each kept component is turned into a 20x20 feature with the same
preprocessing as training (src/char_features.binary_to_feature) and
returned sorted by x-coordinate, so the order is the reading order.
"""
import cv2
import numpy as np

from src.char_features import binary_to_feature


def segment_characters(plate_crop):
    """Return a list of dicts: {bbox (x,y,w,h in plate coords), feature}."""
    # Strip a few pixels around the edge: the plate's black border frame
    # would otherwise connect to everything in the thresholded image and
    # merge all characters into one big contour.
    if plate_crop.shape[0] > 12 and plate_crop.shape[1] > 12:
        plate_crop = plate_crop[4:-4, 4:-4]
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    # Invert: characters become white blobs on a black background.
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove 1-pixel specks
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    ph, pw = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    chars = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not (0.35 * ph <= h <= 0.98 * ph):
            continue
        if not (0.03 * pw <= w <= 0.22 * pw):
            continue
        if cv2.contourArea(cnt) < 30:
            continue
        # Skip anything glued to the plate edge (usually the border)
        if x <= 1 or y <= 1 or x + w >= pw - 1:
            continue
        char_binary = binary[y:y + h, x:x + w]
        chars.append({
            "bbox": (int(x), int(y), int(w), int(h)),
            "feature": binary_to_feature(char_binary),
        })
    # Left-to-right = reading order
    chars.sort(key=lambda c: c["bbox"][0])
    return chars
