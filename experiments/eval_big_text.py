"""Big text (3x/4x/6x zoom of tilted dev photos): does a window/size setting fitted to the font help?
Variants: current G; 'fit' = window, smear and size limits scaled x zoom (done by shrinking G's working
copy by 1/zoom, which is exactly equivalent) + accept 4 lines; 'fit x2' = window 2x larger again.
OCR score on a zoomed photo = visible-text error: each OCR line (>= 8 chars) is matched to its best
place in the page text (rapidfuzz partial match); error = 1 - length-weighted match. Dev pages only."""
import sys, os, glob, json
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np, yaml
from multiprocessing import Pool
from rapidfuzz import fuzz
from experiments._common import load_gray_float32, load_ground_truth
from harness.run_ocr import run_ocr
from modules import geometry_lines as GL
from make_g_size_limits_figure import resize_text, FILES
cfg = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
ZOOMS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
AUTO = {**cfg, "big_letter_check": True, "max_rescale": 8.0, "size_limits": "letters",
        "retry": cfg["retry"] + [{"min_lines": 4}]}   # automatic: no knowledge of the zoom
AUTO = {**AUTO, **{k: v for k, v in cfg.items() if k in ("size_limits", "big_letter_check", "max_rescale", "retry")}}
BIG = [{"sauvola_window": 61, "smear_px": 18, "min_lines": 4},             # window x2
       {"sauvola_window": 121, "smear_px": 36, "min_lines": 4},            # window x4
       {"sauvola_window": 121, "smear_px": 36, "min_lines": 3, "min_margin_lines": 2}]

def variants(z):
    fit = {**cfg, "letter_height_px": None, "work_scale_mult": 1 / z, "min_lines": 4, "retry": [],
           "letter_max_h_frac": 0.04 * z, "letter_max_w_frac": 0.06 * z}   # size limits follow the font too
    return {"current": cfg, "fit": fit, "fit x2": {**fit, "work_scale_mult": 1 / (2 * z), "letter_max_h_frac": 0.08 * z, "letter_max_w_frac": 0.12 * z},
            "fit+2-line margin": {**fit, "min_margin_lines": 2, "min_lines": 3},
            "auto": AUTO,
            "auto+big windows": {**AUTO, "retry": AUTO["retry"] + BIG},
            "bigger window": {**AUTO, "min_work_long_edge": 1000},
            "bigger window+parallel": {**AUTO, "min_work_long_edge": 1000, "parallel_fallback": True},
            "window search": {**AUTO, "min_work_long_edge": 1000, "parallel_fallback": True, "window_search": True},
            "with close-up": {**cfg, "closeup_fallback": True},
            "variance 1.0": {**cfg, "letter_height_px": None, "min_work_long_edge": None, "big_letter_check": False, "variance_trigger": 1.0}}

def visible_err(hyp, ref):
    ref1 = " ".join(ref.split())
    lines = [" ".join(l.split()) for l in hyp.splitlines() if len(l.strip()) >= 8]
    if not lines: return 1.0
    w = np.array([len(l) for l in lines], float)
    m = np.array([fuzz.partial_ratio(l, ref1) / 100 for l in lines])
    return float(1 - (w * m).sum() / w.sum())

def job(arg):
    f, z = arg
    pid = Path(f).stem; a = resize_text(load_gray_float32(Path(f), 2000), z); ref = load_ground_truth(pid[:3])
    row = {"photo": pid, "zoom": z, "no G": visible_err(run_ocr(a), ref)}
    for k, P in {kk: vv for kk, vv in variants(z).items() if kk in ("bigger window+parallel", "with close-up")}.items():
        o, u, fl = GL.apply(a, P)
        real = not fl and not u.get("skipped")          # skipped = returned unchanged, not straightened
        row[k] = visible_err(run_ocr(o), ref) if real else row["no G"]
        row[k + "_ok"] = real
    return row

if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, [(f, z) for z in ZOOMS for f in FILES])
    json.dump(R, open(ROOT / "results/geometry_lines/big_text_dev.json", "w"), indent=0)
    ks = ["no G", "bigger window+parallel", "with close-up"]
    print("zoom | visible-text error (mean of 12)            | G straightened")
    print("     | " + "  ".join(f"{k[:8]:>8}" for k in ks) + " | " + "  ".join(f"{k[:8]:>8}" for k in ks[1:]))
    for z in ZOOMS:
        rr = [r for r in R if r["zoom"] == z]
        e = "  ".join(f"{100*np.mean([r[k] for r in rr]):7.1f}%" for k in ks)
        ok = "  ".join(f"{sum(r[k+'_ok'] for r in rr):5d}/12" for k in ks[1:])
        print(f"{z:>3}x | {e} | {ok}")
