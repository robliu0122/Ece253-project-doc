#!/usr/bin/env python3
"""Public-data check on SmartDoc 2015 Challenge 1 (proposal section 4.3).

--select  picks 60 frames fixed in advance (6 documents x 5 backgrounds x 2 frames, at 1/3 and
          2/3 of each video, so frames are far apart and chosen before any method runs) and
          copies them, their page corners and the 6 clean document scans into data/public_smartdoc/.
default   runs the frozen B (with gate) on those 60 frames and writes results/public/.

Source data: https://github.com/jchazalon/smartdoc15-ch1-dataset (v2.0.0, CC BY 4.0), extracted
to --smartdoc-dir with frames/ and models/ inside. OCR reference text is Tesseract on the clean
scan; it is NOT hand-verified, so OCR numbers here are indicative only.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments._common import get_long_edge_px, resize_long_edge  # noqa: E402
from harness.compute_cer import compute_cer  # noqa: E402
from harness.run_ocr import run_ocr  # noqa: E402
from modules import deblur  # noqa: E402

DOCS = ["datasheet001", "letter001", "magazine001", "paper001", "patent001", "tax001"]
BACKGROUNDS = [f"background0{i}" for i in range(1, 6)]
OUT_DATA = REPO / "data" / "public_smartdoc"
OUT_RES = REPO / "results" / "public"
CORNERS = ("tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y")


def select(smartdoc: Path) -> None:
    rows = list(csv.DictReader(gzip.open(smartdoc / "frames" / "metadata.csv.gz", "rt")))
    picked = []
    for doc in DOCS:
        for bg in BACKGROUNDS:
            video = sorted((r for r in rows if r["bg_name"] == bg and r["model_name"] == doc),
                           key=lambda r: int(r["frame_index"]))
            n = len(video)
            for frac in (1 / 3, 2 / 3):
                picked.append(video[int(n * frac)])
    (OUT_DATA / "frames").mkdir(parents=True, exist_ok=True)
    (OUT_DATA / "clean_scans").mkdir(parents=True, exist_ok=True)
    with open(OUT_DATA / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "document", "background", "frame_index", "file", *CORNERS])
        for r in picked:
            fid = f"{r['model_name']}_{r['bg_name']}_f{int(r['frame_index']):04d}"
            dst = OUT_DATA / "frames" / f"{fid}.jpeg"
            shutil.copy2(smartdoc / "frames" / r["image_path"], dst)
            w.writerow([fid, r["model_name"], r["bg_name"], r["frame_index"], f"frames/{fid}.jpeg",
                        *[r[c] for c in CORNERS]])
    for doc in DOCS:
        shutil.copy2(smartdoc / "models" / "01-original" / f"{doc}.png", OUT_DATA / "clean_scans" / f"{doc}.png")
    print(f"Selected {len(picked)} frames into {OUT_DATA}")


def _load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), np.float32) / 255.0


def _page_crop(gray: np.ndarray, row: dict, margin: float = 0.02) -> np.ndarray:
    xs = [float(row[c]) for c in CORNERS[0::2]]
    ys = [float(row[c]) for c in CORNERS[1::2]]
    h, w = gray.shape
    x0, x1 = int(max(0, min(xs) - margin * w)), int(min(w, max(xs) + margin * w))
    y0, y1 = int(max(0, min(ys) - margin * h)), int(min(h, max(ys) + margin * h))
    return gray[y0:y1, x0:x1]


def _job(task):
    row, params, gate, refs, long_edge = task
    page = resize_long_edge(_page_crop(_load_gray(OUT_DATA / row["file"]), row), long_edge).astype(np.float32)
    ref = refs[row["document"]]
    out = {"frame_id": row["frame_id"], "document": row["document"], "background": row["background"],
           "page_height_px_in_frame": None, "gate_score": deblur.sharpness_score(page)}
    out["raw_cer"] = compute_cer(ref, run_ocr(page))
    gated, used, _ = deblur.apply(page, dict(params, gate_threshold=gate))
    out["gate_decision"] = used.get("gate_decision")
    out["B_gated_cer"] = compute_cer(ref, run_ocr(gated))
    forced, _, _ = deblur.apply(page, dict(params))
    out["B_forced_cer"] = compute_cer(ref, run_ocr(forced))
    return out


def evaluate() -> None:
    cfg = yaml.safe_load((REPO / "configs" / "deblur_frozen.yaml").read_text())
    params = {k: v for k, v in cfg["wiener"].items() if not k.startswith("dev_")}
    gate = float(cfg["gate"]["threshold"])
    long_edge = get_long_edge_px()
    rows = list(csv.DictReader(open(OUT_DATA / "selection.csv")))
    ref_dir = OUT_DATA / "reference_text_unverified"
    ref_dir.mkdir(exist_ok=True)
    refs = {}
    for doc in DOCS:
        refs[doc] = run_ocr(resize_long_edge(_load_gray(OUT_DATA / "clean_scans" / f"{doc}.png"), long_edge).astype(np.float32))
        (ref_dir / f"{doc}.txt").write_text(refs[doc], encoding="utf-8")
    os.environ["OMP_THREAD_LIMIT"] = "1"
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(_job, [(r, params, gate, refs, long_edge) for r in rows])
    for r, row in zip(res, rows):
        ys = [float(row[c]) for c in CORNERS[1::2]]
        r["page_height_px_in_frame"] = round(max(ys) - min(ys))
    OUT_RES.mkdir(parents=True, exist_ok=True)
    with open(OUT_RES / "smartdoc_per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    mean = lambda k: float(np.mean([r[k] for r in res]))  # noqa: E731
    skipped = sum(r["gate_decision"] == "skip" for r in res)
    summary = (f"SmartDoc public check: {len(res)} frames, page height in frame ~{int(np.median([r['page_height_px_in_frame'] for r in res]))} px\n"
               f"mean page CER (vs unverified reference): raw {mean('raw_cer'):.3f} | B gated {mean('B_gated_cer'):.3f} | B forced {mean('B_forced_cer'):.3f}\n"
               f"gate: skipped {skipped}/{len(res)} frames\n")
    (OUT_RES / "smartdoc_summary.txt").write_text(summary)
    print(summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--smartdoc-dir", type=Path)
    args = ap.parse_args()
    if args.select:
        select(args.smartdoc_dir)
    else:
        evaluate()


if __name__ == "__main__":
    main()
