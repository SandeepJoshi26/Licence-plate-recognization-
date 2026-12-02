"""Shared character preprocessing.

Both training (src/train.py) and inference (src/segment.py) must turn a
character into exactly the same 20x20 feature vector, otherwise the SVC
sees a different distribution at test time than it was trained on.

Convention: feature = 20x20 float array, flattened, values in [0, 1],
where 1 = character pixel (white on a black background).
"""
import cv2
import numpy as np


def binary_char_image(gray):
    """Threshold a grayscale character image -> binary (char=white)."""
    # Otsu picks the threshold automatically; the plate text is black on
    # white, so we invert to get white characters on black.
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def crop_to_content(binary):
    """Crop a binary (char=white) image to the character's bounding box."""
    coords = cv2.findNonZero(binary)
    if coords is None:
        return binary
    x, y, w, h = cv2.boundingRect(coords)
    if w == 0 or h == 0:
        return binary
    return binary[y:y + h, x:x + w]


def pad_to_square(img, pad_value=0):
    h, w = img.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=pad_value)


def char_array_to_feature(gray):
    """Grayscale char image -> 400-dim feature vector (20x20, flattened)."""
    bw = binary_char_image(gray)
    cropped = crop_to_content(bw)
    squared = pad_to_square(cropped)
    resized = cv2.resize(squared, (20, 20), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0).flatten()


def binary_to_feature(binary):
    """Binary (char=white) char crop -> 400-dim feature vector."""
    cropped = crop_to_content(binary)
    squared = pad_to_square(cropped)
    resized = cv2.resize(squared, (20, 20), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0).flatten()
