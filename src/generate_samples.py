"""Generate the 3 synthetic sample images in data/samples/.

Each image is a simple car scene (dark background, grey car body,
windows, wheels, headlights) with a clear white rectangular plate.
The plate text is drawn character-by-character with gaps, so the
characters never touch — this is what makes segmentation reliable.
Plate size follows the article: width 15-40% of image width,
height 8-20% of image height (here 300x70 on an 800x520 image).

Run:  python -m src.generate_samples   (from the project root)
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = [
    ("sample1_ABC1234.png", "ABC1234"),
    ("sample2_MH12AB1234.png", "MH12AB1234"),
    ("sample3_DL01XY9876.png", "DL01XY9876"),
]
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
IMG_W, IMG_H = 800, 520
PLATE_W, PLATE_H = 300, 70


def _font(size):
    try:
        return ImageFont.truetype(FONT_BOLD, size)
    except OSError:
        return ImageFont.load_default()


def make_sample(text, path):
    img = Image.new("RGB", (IMG_W, IMG_H), (43, 52, 64))  # dark background
    d = ImageDraw.Draw(img)
    # Car body
    d.rounded_rectangle([40, 130, 760, 430], radius=28, fill=(90, 102, 120))
    # Windows
    d.rounded_rectangle([120, 165, 330, 250], radius=10, fill=(30, 40, 55))
    d.rounded_rectangle([360, 165, 570, 250], radius=10, fill=(30, 40, 55))
    # Wheels
    d.ellipse([120, 400, 210, 470], fill=(15, 15, 15))
    d.ellipse([590, 400, 680, 470], fill=(15, 15, 15))
    # Headlights
    d.ellipse([60, 300, 110, 330], fill=(250, 220, 120))
    d.ellipse([690, 300, 740, 330], fill=(250, 220, 120))

    # Plate, centred on the car body
    px, py = (IMG_W - PLATE_W) // 2, 320
    d.rectangle([px, py, px + PLATE_W, py + PLATE_H], fill=(255, 255, 255),
                outline=(0, 0, 0), width=3)

    # Draw the text character-by-character with even gaps.
    # Pick the largest font that fits inside the plate with padding.
    size = 52
    while size > 20:
        font = _font(size)
        widths = [d.textlength(ch, font=font) for ch in text]
        gap = 6
        if sum(widths) + gap * (len(text) - 1) <= PLATE_W - 24:
            break
        size -= 2
    font = _font(size)
    widths = [d.textlength(ch, font=font) for ch in text]
    gap = 6
    total = sum(widths) + gap * (len(text) - 1)
    x = px + (PLATE_W - total) / 2
    # Vertical centre (account for the font's own bbox)
    bbox = d.textbbox((0, 0), "A", font=font)
    y = py + (PLATE_H - (bbox[3] - bbox[1])) / 2 - bbox[1]
    for ch, w in zip(text, widths):
        d.text((x, y), ch, font=font, fill=(0, 0, 0))
        x += w + gap

    img.save(path)
    print(f"Wrote {path}  (plate: {text})")


def main():
    out_dir = PROJECT_ROOT / "data" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = {}
    for filename, text in SAMPLES:
        make_sample(text, out_dir / filename)
        expected[filename] = text
    with open(out_dir / "expected.json", "w") as f:
        json.dump(expected, f, indent=2)
    print(f"Wrote {out_dir / 'expected.json'}")


if __name__ == "__main__":
    main()
