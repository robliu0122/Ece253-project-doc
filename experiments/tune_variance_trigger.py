"""Sweet spot for Ian's variance-triggered window (dev pages only).
Rule: window 31; while blob-height std/mean > T: window = 2*window+1 (max 255).
Two ways to use it: 'pure' (the rule replaces the letter-height rescale) and 'fallback' (current G first,
the rule only as an extra retry when G fails). Scores: dev 16 pt CER (B -> G, all 72 dev photos) and
visible-text OCR error on 3x/4x/6x/8x zooms of the 12 tilted dev photos. 'straightened' excludes skips."""
import sys, os, glob, json, collections
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from harness.run_ocr import run_ocr
from modules import geometry_lines as GL, deblur
from make_g_size_limits_figure import resize_text, FILES
from eval_big_text import visible_err
c = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
PURE = {**c, "letter_height_px": None, "min_work_long_edge": None, "big_letter_check": False}
TS = [0.5, 0.6, 0.7, 0.8, 1.0, 1.3]
VARS = {"current": c}
for T in TS:
    VARS[f"pure {T}"] = {**PURE, "variance_trigger": T}
    VARS[f"fallback {T}"] = {**c, "retry": c["retry"] + [{"variance_trigger": T, "letter_height_px": None, "min_work_long_edge": None, "big_letter_check": False}]}
w = yaml.safe_load(open(ROOT / "configs/deblur_frozen.yaml"))
BP = {k: w["wiener"][k] for k in ("method", "psf", "sigma", "regularization", "boundary", "pad_width", "taper_width")}
DEV = ["D01", "D02", "D05", "D06", "D09", "D10"]
devfs = [f for f in sorted(glob.glob(str(ROOT / "data/photos/*/D*.jpg"))) if Path(f).stem[:3] in DEV]

def dev_job(f):
    pid = Path(f).stem; a = load_gray_float32(Path(f), 2000); ref = load_ground_truth(pid[:3])
    if deblur.gate(a, threshold=w["gate"]["threshold"]): a = deblur.apply(a, BP)[0]
    base = ocr_scores(a, ref)["cer_pt16"]; out = {"photo": pid}
    cache = {}
    for k, P in VARS.items():
        o, u, fl = GL.apply(a, P)
        if fl or u.get("skipped"): out[k] = base; continue
        key = o.tobytes()[:2000] + bytes(str(o.shape), "ascii")
        out[k] = cache.setdefault(key, ocr_scores(o, ref)["cer_pt16"])
    return out

def big_job(arg):
    f, z = arg; a = resize_text(load_gray_float32(Path(f), 2000), z); ref = load_ground_truth(Path(f).stem[:3])
    base = visible_err(run_ocr(a), ref); out = {"zoom": z}
    for k, P in VARS.items():
        o, u, fl = GL.apply(a, P)
        real = not fl and not u.get("skipped")
        out[k] = (visible_err(run_ocr(o), ref) if real else base, real)
    return out

if __name__ == "__main__":
    with Pool(8) as p:
        D = p.map(dev_job, devfs)
        B = p.map(big_job, [(f, z) for z in (0.3, 3.0, 4.0, 6.0, 8.0) for f in FILES])
    json.dump({"dev": D, "big": B}, open(ROOT / "results/geometry_lines/tune_variance_trigger.json", "w"))
    def dev_score(k):
        by = collections.defaultdict(list)
        for r in D: by[r["photo"][:3]].append(r[k])
        return 100 * np.mean([np.median(v) for v in by.values()])
    print(f"{'variant':16} | dev 16pt | " + " | ".join(f"{z:g}x err / straightened" for z in (0.3, 3.0, 4.0, 6.0, 8.0)))
    for k in VARS:
        cells = []
        for z in (0.3, 3.0, 4.0, 6.0, 8.0):
            rr = [r[k] for r in B if r["zoom"] == z]
            cells.append(f"{100*np.mean([x[0] for x in rr]):5.1f}% / {sum(x[1] for x in rr):2d}")
        print(f"{k:16} | {dev_score(k):6.1f}%  | " + " | ".join(f"{x:>21}" for x in cells))
    nog = {z: 100 * np.mean([visible_err(run_ocr(resize_text(load_gray_float32(Path(f), 2000), z)), load_ground_truth(Path(f).stem[:3])) for f in FILES[:0]]) if False else None for z in ()}
