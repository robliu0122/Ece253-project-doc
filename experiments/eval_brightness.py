"""Retest the whole pipeline (B gated -> G -> L) with and without brightness normalisation, on real photos and
on the same photos made dark (x0.3, x0.15, x0.07 + camera noise sigma 1.5 grey levels).
usage: ECE253_L_DIR=... .venv/bin/python experiments/eval_brightness.py dev|test
16 pt CER: median per document, mean over documents (same as eval_geometry)."""
import sys, os, glob, json, collections, zlib
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from modules import geometry_lines as GL, deblur, brightness

split = sys.argv[1]
sys.path.insert(0, os.environ["ECE253_L_DIR"]); import illumination_local as L
LP = json.load(open(os.path.join(os.environ["ECE253_L_DIR"], "illumination_params.json")))["baseline_sauvola"]
docs = {"dev": ["D01", "D02", "D05", "D06", "D09", "D10"], "test": ["D03", "D04", "D07", "D08", "D11", "D12"]}[split]
w = yaml.safe_load(open(ROOT / "configs/deblur_frozen.yaml"))
BP = {k: w["wiener"][k] for k in ("method", "psf", "sigma", "regularization", "boundary", "pad_width", "taper_width")}
TH = w["gate"]["threshold"]
GCFG = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
LEVELS = [1.0, 0.3, 0.15, 0.07]
fs = [f for f in sorted(glob.glob(str(ROOT / "data/photos/*/D*.jpg"))) if Path(f).stem[:3] in docs]


def darken(a, f, pid):
    if f == 1.0: return a
    rng = np.random.default_rng(zlib.crc32(pid.encode()))
    return (np.clip(np.rint(a * f * 255 + rng.normal(0, 1.5, a.shape)), 0, 255) / 255).astype(np.float32)


def pipeline(img, norm, noise_gate=False):
    info = {}
    if norm: img, u, _ = brightness.apply(img); info["gain"] = u["gain"]
    info["B"] = bool(brightness.gate(img, TH) if noise_gate else deblur.gate(img, threshold=TH))
    if info["B"]: img = deblur.apply(img, BP)[0]
    o, u, fl = GL.apply(img, GCFG)
    info["G"] = not fl and not u.get("skipped")
    if info["G"]: img = o
    return img, L.apply(img, LP)[0], info


def job(arg):
    f, lv = arg; pid = Path(f).stem; ref = load_ground_truth(pid[:3])
    a = darken(load_gray_float32(Path(f), 2000), lv, pid)
    row = {"photo": pid, "level": lv}
    for name, norm, ng in (("current", False, False), ("normalised", True, False), ("norm+noise gate", True, True)):
        bg, bgl, info = pipeline(a, norm, ng)
        row[name] = {"BG": ocr_scores(bg, ref)["cer_pt16"], "BGL": ocr_scores(bgl, ref)["cer_pt16"], **info}
    return row


def agg(rows, name, k):
    by = collections.defaultdict(list)
    for r in rows: by[r["photo"][:3]].append(r[name][k])
    return 100 * np.mean([np.median(v) for v in by.values()])


if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, [(f, l) for l in LEVELS for f in fs])
    json.dump(R, open(ROOT / f"results/geometry_lines/brightness_{split}.json", "w"), indent=0)
    print(f"{split}: 16 pt CER (median per doc, mean over docs), {len(fs)} photos per level")
    V = ["current", "normalised", "norm+noise gate"]
    print("brightness | " + " | ".join(f"{v} B+G, B+G+L" for v in V) + " | B runs | G straightens")
    for l in LEVELS:
        rr = [r for r in R if r["level"] == l]
        print(f"x{l:<5} | " + " | ".join(f"{agg(rr, v, 'BG'):5.1f}%, {agg(rr, v, 'BGL'):5.1f}%" for v in V) + " | "
              + "/".join(str(sum(r[v]['B'] for r in rr)) for v in V) + " | " + "/".join(str(sum(r[v]['G'] for r in rr)) for v in V))
    rr = [r for r in R if r["level"] == 1.0]
    ch = [r["photo"] for r in rr if r["current"]["B"] != r["norm+noise gate"]["B"] or r["current"]["G"] != r["norm+noise gate"]["G"]]
    print("real photos whose B or G decision changed with normalisation:", ch or "none")
    print("gain on real photos: min %.3f max %.3f" % (min(r["normalised"]["gain"] for r in rr), max(r["normalised"]["gain"] for r in rr)))
