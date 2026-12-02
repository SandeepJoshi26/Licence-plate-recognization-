"""Stage 3 (inference): recognise segmented characters with the SVC.

Loads models/char_svc.joblib (trained by src/train.py) and predicts one
character per segmented component, with a probability as confidence.
"""
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_model(model_path=None):
    path = Path(model_path) if model_path else PROJECT_ROOT / "models" / "char_svc.joblib"
    bundle = joblib.load(path)
    return bundle["model"], bundle["classes"]


def recognize_features(features, model=None):
    """features: list of 400-dim vectors -> (text, confidences)."""
    if model is None:
        model, _ = load_model()
    if not features:
        return "", []
    X = np.array(features)
    preds = model.predict(X)
    text = "".join(str(p) for p in preds)
    try:
        proba = model.predict_proba(X)
        confidences = [float(np.max(row)) for row in proba]
    except Exception:
        confidences = [1.0] * len(preds)
    return text, confidences
