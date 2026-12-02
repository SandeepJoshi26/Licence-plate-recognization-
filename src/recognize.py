"""Stage 3 (inference): recognise segmented characters with the SVC.

Loads models/char_svc.joblib (trained by src/train.py) and predicts one
character per segmented component, with a probability as confidence.
"""
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_CACHED_MODEL = None


def _train_fast(path):
    """Train the SVC without cross-validation, for cloud deploys where
    models/char_svc.joblib was not uploaded. Saves the model so the
    next call loads it from disk instead of retraining."""
    import random

    from sklearn.svm import SVC

    from src.train import CHARACTERS, build_dataset

    np.random.seed(42)
    random.seed(42)
    X, y = build_dataset()
    clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True,
              random_state=42)
    clf.fit(X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "classes": list(CHARACTERS)}, path)
    return clf, list(CHARACTERS)


def load_model(model_path=None):
    global _CACHED_MODEL
    if _CACHED_MODEL is not None and model_path is None:
        return _CACHED_MODEL
    path = Path(model_path) if model_path else PROJECT_ROOT / "models" / "char_svc.joblib"
    if path.exists():
        bundle = joblib.load(path)
        result = (bundle["model"], bundle["classes"])
    else:
        result = _train_fast(path)
    if model_path is None:
        _CACHED_MODEL = result
    return result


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
