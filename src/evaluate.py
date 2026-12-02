"""Run the pipeline on every sample in data/samples/ and record results
in reports/metrics.json (expected vs predicted, correct/incorrect).

Run:  python -m src.evaluate   (from the project root, after training)
"""
import json
from pathlib import Path

from src.pipeline import recognize_plate

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    samples_dir = PROJECT_ROOT / "data" / "samples"
    expected = json.loads((samples_dir / "expected.json").read_text())
    metrics_path = PROJECT_ROOT / "reports" / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    results = {}
    n_correct = 0
    for filename, exp in expected.items():
        r = recognize_plate(str(samples_dir / filename))
        pred = r["text"]
        ok = pred == exp
        n_correct += ok
        results[filename] = {
            "expected": exp,
            "predicted": pred,
            "correct": bool(ok),
            "plate_bbox": list(r["plate_bbox"]) if r["plate_bbox"] else None,
            "mean_confidence": (sum(r["confidences"]) / len(r["confidences"])
                                if r["confidences"] else None),
        }
        print(f"{filename}: expected={exp}  predicted={pred}  {'OK' if ok else 'WRONG'}")

    metrics["samples"] = results
    metrics["sample_accuracy"] = f"{n_correct}/{len(expected)}"
    metrics_path.parent.mkdir(exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSample accuracy: {n_correct}/{len(expected)} — wrote {metrics_path}")


if __name__ == "__main__":
    main()
