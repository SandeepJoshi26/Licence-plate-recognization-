"""Command-line entry point for the full LPR pipeline.

Usage:
    python run_pipeline.py --image data/samples/sample1_ABC1234.png
    python run_pipeline.py --image path/to/your/car.jpg --save-annotated out.png
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import recognize_plate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="License Plate Recognition")
    parser.add_argument("--image", required=True, help="Path to a car/plate image")
    parser.add_argument("--save-annotated", default=None,
                        help="Optional path to save the annotated image")
    args = parser.parse_args()

    result = recognize_plate(args.image)
    if result["plate_bbox"] is None:
        print("No license plate detected.")
        return 1
    print(f"Plate box: {result['plate_bbox']}")
    print(f"Recognised text: {result['text']}")
    if result["confidences"]:
        conf = ", ".join(f"{c:.2f}" for c in result["confidences"])
        print(f"Per-character confidence: [{conf}]")
        print(f"Mean confidence: {sum(result['confidences']) / len(result['confidences']):.2f}")
    if args.save_annotated:
        cv2.imwrite(args.save_annotated, result["annotated"])
        print(f"Annotated image saved to {args.save_annotated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
