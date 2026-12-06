"""Retest on all 72 dev photos at text size 1x, 2x, 3x, 4x and brightness x1 / x0.3:
  G alone (photo -> G -> OCR) and the whole pipeline (B gated -> G -> L -> OCR),
  each 'current' (frozen) vs 'new' (brightness normalisation first + noise-aware B gate).
Score: visible-text error (eval_big_text.visible_err) at every size, so sizes compare; plus 16 pt CER at 1x.
Aggregation: median per document, mean over the 6 dev documents.
usage: ECE253_L_DIR=... .venv/bin/python experiments/eval_sizes_pipeline.py"""
import sys, os, glob, json, collections, zlib
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from harness.run_ocr import run_ocr
from modules import geometry_lines as GL, deblur, brightness
from make_g_size_limits_figure import resize_text
from eval_big_text import visible_err
sys.path.insert(0, os.environ["ECE253_L_DIR"]); import illumination_local as L
LP = json.load(open(os.path.join(os.environ["ECE253_L_DIR"], "illumination_params.json")))["baseline_sauvola"]
w = yaml.safe_load(open(ROOT / "configs/deblur_frozen.yaml"))
BP = {k: w["wiener"][k] for k in ("method", "psf", "sigma", "regularization", "boundary", "pad_width", "taper_width")}
TH = w["gate"]["threshold"]
GCFG = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
DEV = ["D01", "D02", "D05", "D06", "D09", "D10"]
SIZES, LEVELS = [1.0, 2.0, 3.0, 4.0], [1.0, 0.3]
fs = [f for f in sorted(glob.glob(str(ROOT / "data/photos/*/D*.jpg"))) if Path(f).stem[:3] in DEV]


def darken(a, f, pid):
    if f == 1.0: return a
    rng = np.random.default_rng(zlib.crc32(pid.encode()))
    return (np.clip(np.rint(a * f * 255 + rng.normal(0, 1.5, a.shape)), 0, 255) / 255).astype(np.float32)


def g(img):
    o, u, fl = GL.apply(img, GCFG); ok = not fl and not u.get("skipped")
    return (o if ok else img), ok


def score(img, ref, z):
    t = run_ocr(img); r = {"vis": visible_err(t, ref)}
    if z == 1.0: r["cer16"] = ocr_scores(img, ref)["cer_pt16"]
    return r


def job(arg):
    f, z, lv = arg; pid = Path(f).stem; ref = load_ground_truth(pid[:3])
    a = load_gray_float32(Path(f), 2000)
    # clip: cubic enlargement undershoots slightly below 0, and B refuses (returns the input) outside [0, 1]
    a = darken(np.clip(resize_text(a, z), 0, 1).astype(np.float32) if z != 1.0 else a, lv, pid)
    row = {"photo": pid, "size": z, "level": lv, "input": score(a, ref, z)}
    for name, new in (("current", False), ("new", True)):
        x = brightness.apply(a)[0] if new else a
        go, gok = g(x)
        row[f"G {name}"] = {**score(go, ref, z), "G": gok}
        b = brightness.gate(x, TH) if new else deblur.gate(x, threshold=TH)
        y = deblur.apply(x, BP)[0] if b else x
        y, gok2 = g(y)
        row[f"BGL {name}"] = {**score(L.apply(y, LP)[0], ref, z), "B": bool(b), "G": gok2}
    return row


def agg(rows, col, k):
    by = collections.defaultdict(list)
    for r in rows: by[r["photo"][:3]].append(r[col][k])
    return 100 * np.mean([np.median(v) for v in by.values()])


if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, [(f, z, l) for l in LEVELS for z in SIZES for f in fs], chunksize=4)
    json.dump(R, open(ROOT / "results/geometry_lines/sizes_pipeline_dev.json", "w"), indent=0)
    cols = ["input", "G current", "G new", "BGL current", "BGL new"]
    for l in LEVELS:
        print(f"\nbrightness x{l}: visible-text error, 72 dev photos (median per doc, mean over docs)")
        print("size | " + " | ".join(f"{c:>11}" for c in cols) + " | G straightens cur/new | B runs cur/new")
        for z in SIZES:
            rr = [r for r in R if r["size"] == z and r["level"] == l]
            print(f"{z:3}x | " + " | ".join(f"{agg(rr, c, 'vis'):10.1f}%" for c in cols)
                  + f" | {sum(r['G current']['G'] for r in rr)}/{sum(r['G new']['G'] for r in rr)}"
                  + f" | {sum(r['BGL current']['B'] for r in rr)}/{sum(r['BGL new']['B'] for r in rr)}")
        rr = [r for r in R if r["size"] == 1.0 and r["level"] == l]
        print("1x 16 pt CER: " + " | ".join(f"{c} {agg(rr, c, 'cer16'):.1f}%" for c in cols))
