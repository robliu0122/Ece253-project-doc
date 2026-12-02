#!/usr/bin/env python3
"""Crop each full-frame photo to its page so background objects (the printed box) stay out of OCR.

Reads data/photos_original/<owner>/<photo_id>.jpg and data/photos/crop_boxes.csv (page bounds as fractions
of the upright image, read by eye on the sharp shot; each blur shot reuses its sharp partner's
box because the phone did not move between them). rot90_ccw turns the crop so text reads
upright (chosen on the sharp shot by OCR; blur shots inherit it, corrected for the iOS rotation flag). Adds a small margin so page edges stay visible
for geometry (G), applies EXIF orientation, and writes data/photos/<owner>/<photo_id>.jpg with the
original EXIF (orientation reset to 1). Re-runnable; originals are never modified.
"""
import argparse, csv
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--margin", type=float, default=0.02, help="extra fraction of the image on each side")
    args = ap.parse_args()
    boxes = {r["photo_id"]: r for r in csv.DictReader(open(ROOT / "data/photos/crop_boxes.csv"))}
    n = 0
    for src in sorted((ROOT / "data/photos_original").glob("*/*.jpg")):
        b = boxes[src.stem]
        with Image.open(src) as im:
            exif = im.getexif()
            up = ImageOps.exif_transpose(im)
        W, H = up.size
        m = args.margin
        box = (int(max(0, float(b["x0"]) - m) * W), int(max(0, float(b["y0"]) - m) * H),
               int(min(1, float(b["x1"]) + m) * W), int(min(1, float(b["y1"]) + m) * H))
        exif[0x0112] = 1
        dst = ROOT / "data/photos" / src.parent.name / src.name
        out = up.crop(box)
        k = int(b.get("rot90_ccw") or 0) % 4  # quarter turns CCW so text reads upright
        if k:
            out = out.rotate(90 * k, expand=True)
        out.save(dst, quality=95, exif=exif.tobytes())
        n += 1
    print(f"Cropped {n} photos into data/photos/")

if __name__ == "__main__":
    main()
