"""Stage 1: license-plate detection.

Article's approach, adapted to OpenCV contours:
  1. Grayscale -> blur -> Otsu threshold. The plate is a bright white
     rectangle on a darker car/body, so it stands out as a white blob.
  2. Connected-component / contour analysis on that binary image.
  3. Filter candidates by the article's ratios:
       plate width  = 15-40% of image width
       plate height =  8-20% of image height
       (plus: roughly rectangular, width > height, aspect ratio 2-6)
  4. Vertical-projection scoring: inside a real plate there is dark
     text, so a good candidate has a sensible fraction of dark pixels
     and several internal contours (the characters). The candidate
     with the best score wins.

Returns (x, y, w, h) in image coordinates, or None if nothing qualifies.
"""
import cv2
import numpy as np


def _score_candidate(gray, x, y, w, h):
    """Score a candidate plate region; higher = more plate-like."""
    crop = gray[y:y + h, x:x + w]
    if crop.size == 0:
        return -1.0
    # Dark-pixel fraction inside the plate (the characters). A real
    # plate is mostly white with 5-35% dark text; a plain white blob
    # or a window scores badly.
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_frac = float(np.mean(bw < 128))
    if dark_frac < 0.03 or dark_frac > 0.45:
        return -1.0
    # Vertical projection: how many columns contain dark pixels?
    # Text spans most of the plate width, so most columns should.
    col_has_text = np.mean(np.any(bw < 128, axis=0))
    if col_has_text < 0.4:
        return -1.0
    # Count internal contours (characters) — a plate has several.
    inv = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    n_chars = sum(1 for c in contours
                  if 0.3 * h < cv2.boundingRect(c)[3] < 0.95 * h
                  and cv2.contourArea(c) > 20)
    if n_chars < 3:
        return -1.0
    # Prefer dark fractions near ~0.15 and many character-like blobs.
    score = 1.0 - abs(dark_frac - 0.15) + 0.1 * min(n_chars, 12) + col_has_text
    return score


def detect_plate(image):
    """Detect the plate in a BGR image. Returns (x, y, w, h) or None."""
    if image is None:
        return None
    img_h, img_w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binary image: bright regions (the white plate) become white.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Clean up small specks, close small gaps in the plate border.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, -1.0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Article's size filters (with a little slack for real photos)
        if not (0.12 * img_w <= w <= 0.45 * img_w):
            continue
        if not (0.05 * img_h <= h <= 0.25 * img_h):
            continue
        if w <= h or not (2.0 <= w / max(h, 1) <= 7.0):
            continue
        # Roughly rectangular: contour area close to bounding-box area
        rect_area = w * h
        if rect_area == 0 or cv2.contourArea(cnt) / rect_area < 0.55:
            continue
        score = _score_candidate(gray, x, y, w, h)
        if score > best_score:
            best, best_score = (x, y, w, h), score
    return best


def crop_plate(image, bbox, pad=2):
    x, y, w, h = bbox
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, image.shape[1]), min(y + h + pad, image.shape[0])
    return image[y0:y1, x0:x1]
