"""Stage 3 (training): train the character classifier.

The original article trained an SVC on 20x20 character images, 10 images
per character, excluding O and I (they look like 0 and 1). No external
dataset is needed here: we generate synthetic training data locally with
Pillow, rendering every character in several fonts / sizes, with small
rotations, noise and blur — then we convert each render to exactly the
same 20x20 feature used at inference time (see src/char_features.py).

Model: SVC (RBF kernel, probability=True so we get a per-character
confidence). Evaluated with 4-fold cross-validation, as in the article.
Saves:
  models/char_svc.joblib   — the trained classifier + class list
  reports/metrics.json     — CV accuracy, training-set size, classes
Run:  python src/train.py   (from the project root)
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
import joblib

from src.char_features import char_array_to_feature

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 34 classes: digits + A-Z, excluding O and I (confusable with 0 and 1)
CHARACTERS = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
N_PER_CHAR = 90  # 34 * 90 = 3060 training images


def _load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def render_character(char, rng):
    """Render one character with random style; return a grayscale array."""
    canvas = Image.new("L", (60, 60), 255)  # white background
    draw = ImageDraw.Draw(canvas)
    font = _load_font(rng.choice(FONT_PATHS), rng.randint(30, 44))
    # Centre the character
    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((60 - w) / 2 - bbox[0], (60 - h) / 2 - bbox[1]),
              char, font=font, fill=0)  # black text
    # Small rotation, like a slightly tilted plate photo
    angle = rng.uniform(-6, 6)
    canvas = canvas.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
    # Occasional blur / noise, like a real photo
    if rng.random() < 0.3:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    arr = np.array(canvas)
    if rng.random() < 0.3:
        noise = np.random.normal(0, 8, arr.shape)
        arr = np.clip(arr.astype(float) + noise, 0, 255).astype(np.uint8)
    return arr


def build_dataset(seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for ch in CHARACTERS:
        for _ in range(N_PER_CHAR):
            gray = render_character(ch, rng)
            X.append(char_array_to_feature(gray))
            y.append(ch)
    return np.array(X), np.array(y)


def main():
    # Seed numpy globally so the noise inside render_character is reproducible
    np.random.seed(42)
    random.seed(42)
    print(f"Generating synthetic training data: {len(CHARACTERS)} classes x {N_PER_CHAR} = {len(CHARACTERS) * N_PER_CHAR} samples")
    X, y = build_dataset()
    print(f"Feature shape: {X.shape}  (each char = 20x20 = 400 pixels)")

    clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True,
              random_state=42)
    scores = cross_val_score(clf, X, y, cv=4)
    print(f"4-fold CV accuracy: {scores.mean():.4f}  (folds: {np.round(scores, 4)})")

    clf.fit(X, y)
    print(f"Train accuracy (on the training set): {clf.score(X, y):.4f}")

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "classes": list(CHARACTERS)},
                models_dir / "char_svc.joblib")
    print(f"Saved model to {models_dir / 'char_svc.joblib'}")

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    metrics = {
        "task": "license plate character recognition (SVC, 20x20 features)",
        "characters": CHARACTERS,
        "n_classes": len(CHARACTERS),
        "n_training_samples": int(len(X)),
        "samples_per_class": N_PER_CHAR,
        "cv_folds": 4,
        "cv_accuracy_mean": float(scores.mean()),
        "cv_accuracy_folds": [float(s) for s in scores],
        "train_accuracy": float(clf.score(X, y)),
        "model": "SVC(kernel=rbf, C=10, gamma=scale, probability=True)",
        "samples": {},
    }
    with open(reports_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {reports_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
