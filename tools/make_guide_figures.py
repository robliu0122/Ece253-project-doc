#!/usr/bin/env python3
"""Draw the picture trees used in README.md and guide/ (repo map, progress, pipeline).

Edit the lists below and re-run:  .venv/bin/python tools/make_guide_figures.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "guide" / "figures"
FONT = "/usr/share/fonts/truetype/dejavu/"
BOLD = ImageFont.truetype(FONT + "DejaVuSans-Bold.ttf", 30)
REG = ImageFont.truetype(FONT + "DejaVuSans.ttf", 28)
SMALL = ImageFont.truetype(FONT + "DejaVuSans.ttf", 24)
GREY, DARK = (120, 120, 120), (30, 30, 30)
BADGE = {"done": ((52, 168, 83), "done"), "wait": ((251, 188, 5), "waiting"), "todo": ((66, 133, 244), "to do")}

# (depth, kind, name, note, badge); kind d=folder f=file t=task
REPO = [
    (0, "d", "Ece253-project-doc", "", None),
    (1, "f", "README.md", "start here", "star"),
    (1, "d", "guide", "7 short chapters + figures", None),
    (1, "d", "configs", "settings", None),
    (2, "f", "ocr.yaml", "OCR settings (draft)", "wait"),
    (2, "f", "deblur_frozen.yaml", "B settings", "done"),
    (1, "d", "data", "", None),
    (2, "d", "printed_pages", "12 PDFs we printed", None),
    (2, "d", "page_text", "correct text of each page", None),
    (2, "d", "photos", "144 cropped photos", None),
    (2, "d", "public_smartdoc", "60 public frames", None),
    (2, "f", "capture_log.xlsx", "one row per photo", None),
    (1, "d", "modules", "", None),
    (2, "f", "deblur.py", "B  Ian", "done"),
    (2, "f", "geometry.py", "G  Tianyu", "wait"),
    (2, "f", "illumination.py", "L  Rob", "wait"),
    (1, "d", "harness", "OCR + scoring", None),
    (1, "d", "tools", "helpers", None),
    (1, "d", "experiments", "steps 5-8 + public check", None),
    (1, "d", "results", "", None),
    (2, "d", "synthetic", "step 5", None),
    (2, "d", "gate", "step 6", None),
    (2, "d", "tuning", "step 7", None),
    (2, "d", "test", "step 8 + slide images", None),
    (2, "d", "public", "SmartDoc check", None),
]
PROGRESS = [
    (0, "t", "ECE 253 - Defocus (B)", "", None),
    (1, "t", "1. Setup", "", "done"),
    (2, "t", "Python + Tesseract 5.3.4", "", "done"),
    (2, "t", "12 PDFs + page text", "", "done"),
    (2, "t", "OCR settings", "team OK needed", "wait"),
    (1, "t", "2. Photos", "", "done"),
    (2, "t", "144 photos taken", "", "done"),
    (2, "t", "renamed, cropped, upright", "", "done"),
    (2, "t", "page corners", "for G", "wait"),
    (1, "t", "3. Synthetic test", "step 5", "done"),
    (1, "t", "4. Sharpness gate", "step 6", "done"),
    (1, "t", "5. Tune B on dev", "74.7% -> 17.3%", "done"),
    (1, "t", "6. Test run", "65.3% -> 37.6%", "done"),
    (2, "t", "G + L combinations", "Tianyu / Rob", "wait"),
    (2, "t", "baseline-only pipeline", "after G + L", "wait"),
    (1, "t", "7. Public data (SmartDoc)", "", "done"),
    (1, "t", "8. Share", "GitHub + guide", "done"),
    (2, "t", "message the team", "you", "todo"),
    (1, "t", "9. Slides", "upload by Dec 7", "todo"),
    (1, "t", "10. Report", "Dec 11", "todo"),
]


def draw_tree(items, path, width=1150):
    row, ind, x0, y0 = 56, 60, 40, 40
    im = Image.new("RGB", (width, y0 * 2 + row * len(items)), "white")
    d = ImageDraw.Draw(im)
    for i, (dep, kind, name, note, st) in enumerate(items):
        y, x = y0 + i * row, x0 + dep * ind
        if dep:
            j = max(p for p in range(i) if items[p][0] == dep - 1)
            px = x0 + (dep - 1) * ind + 17
            d.line((px, y0 + j * row + 34, px, y + 18), fill=(170, 170, 170), width=3)
            d.line((px, y + 18, x - 4, y + 18), fill=(170, 170, 170), width=3)
        if kind == "d":
            d.rounded_rectangle((x, y + 8, x + 36, y + 32), 4, fill=(66, 133, 244))
            d.rounded_rectangle((x, y + 4, x + 15, y + 12), 3, fill=(66, 133, 244))
        elif kind == "f":
            c = (234, 67, 53) if st == "star" else (110, 110, 110)
            d.polygon([(x + 4, y + 2), (x + 22, y + 2), (x + 32, y + 12), (x + 32, y + 34), (x + 4, y + 34)],
                      fill="white", outline=c, width=3)
        elif st == "done":
            d.ellipse((x, y + 4, x + 30, y + 34), fill=BADGE["done"][0])
            d.line((x + 8, y + 19, x + 13, y + 25, x + 23, y + 12), fill="white", width=4)
        elif st:
            d.ellipse((x, y + 4, x + 30, y + 34), outline=BADGE[st][0], width=4)
        else:
            d.rounded_rectangle((x, y + 4, x + 30, y + 34), 6, fill=(60, 60, 60))
        f = BOLD if (kind == "d" or (kind == "t" and dep <= 1)) else REG
        d.text((x + 46, y + 2), name, font=f, fill=DARK)
        tx = x + 46 + d.textlength(name, font=f) + 16
        if note:
            d.text((tx, y + 6), note, font=SMALL, fill=GREY)
            tx += d.textlength(note, font=SMALL) + 14
        if st in ("wait", "todo") or (st == "done" and kind == "f"):
            c, lab = BADGE[st]
            w = d.textlength(lab, font=SMALL) + 24
            d.rounded_rectangle((tx, y + 4, tx + w, y + 34), 15, fill=c)
            d.text((tx + 12, y + 6), lab, font=SMALL, fill="white")
    im.save(path)


def draw_pipeline(path):
    boxes = [("photo", (230, 230, 230)), ("gate", (251, 188, 5)), ("B  deblur", (52, 168, 83)),
             ("G  rectify", (66, 133, 244)), ("L  light", (66, 133, 244)), ("OCR", (230, 230, 230)),
             ("CER score", (230, 230, 230))]
    bw, bh, gap = 190, 80, 50
    im = Image.new("RGB", (len(boxes) * (bw + gap) + 20, 300), "white")
    d = ImageDraw.Draw(im)
    for i, (lab, c) in enumerate(boxes):
        x = 20 + i * (bw + gap)
        d.rounded_rectangle((x, 60, x + bw, 60 + bh), 14, fill=c)
        tc = "white" if c[0] < 200 else DARK
        d.text((x + bw / 2, 100), lab, font=BOLD, fill=tc, anchor="mm")
        if i:
            d.line((x - gap + 4, 100, x - 6, 100), fill=DARK, width=4)
            d.polygon([(x - 6, 92), (x - 6, 108), (x + 2, 100)], fill=DARK)
    gx = 20 + 1 * (bw + gap) + bw / 2
    bx = 20 + 3 * (bw + gap) - gap / 2
    d.line((gx, 140, gx, 220, bx, 220, bx, 104), fill=GREY, width=3)
    d.text((gx + 12, 228), "already sharp -> skip B", font=SMALL, fill=GREY)
    d.text((20, 10), "fixed order: B -> G -> L -> OCR", font=SMALL, fill=GREY)
    im.save(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    draw_tree(REPO, OUT / "repo_map.png")
    draw_tree(PROGRESS, OUT / "progress.png", width=1050)
    draw_pipeline(OUT / "pipeline.png")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
