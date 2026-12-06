"""Fact check: each Sauvola window FIXED (no adaptive search) at each text size, on the 12 tilted dev
photos. Reports photos really straightened (skips excluded) and visible-text OCR error; compares with the
adaptive (current) G. The retry ladder is off so each window is tested on its own."""
import sys, os, json
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from harness.run_ocr import run_ocr
from modules import geometry_lines as GL
from make_g_size_limits_figure import resize_text, FILES
from eval_big_text import visible_err
c = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
WINDOWS = [31, 63, 95, 127, 191, 255]
SIZES = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
FIX = {**c, "letter_height_px": None, "min_work_long_edge": None, "big_letter_check": False, "retry": []}
VARS = {f"w{W}": {**FIX, "fixed_window": W} for W in WINDOWS}
VARS["adaptive"] = c

def job(arg):
    f, z = arg; a = resize_text(load_gray_float32(Path(f), 2000), z) if z != 1 else load_gray_float32(Path(f), 2000)
    ref = load_ground_truth(Path(f).stem[:3]); base = visible_err(run_ocr(a), ref)
    out = {"zoom": z, "photo": Path(f).stem, "noG": base}
    for k, P in VARS.items():
        o, u, fl = GL.apply(a, P); real = not fl and not u.get("skipped")
        out[k] = (visible_err(run_ocr(o), ref) if real else base, real, u.get("window_px"))
    return out

if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, [(f, z) for z in SIZES for f in FILES])
    json.dump(R, open(ROOT / "results/geometry_lines/fixed_window_grid.json", "w"))
    ks = list(VARS)
    print("OCR error on visible text (photos straightened of 12); best fixed window per size marked *")
    print(f"{'size':>5} | {'no G':>6} | " + " | ".join(f"{k:>11}" for k in ks))
    for z in SIZES:
        rr = [r for r in R if r["zoom"] == z]
        errs = {k: 100 * np.mean([r[k][0] for r in rr]) for k in ks}
        best = min((k for k in ks if k != "adaptive"), key=lambda k: errs[k])
        cells = [f"{errs[k]:5.1f}% ({sum(r[k][1] for r in rr):2d}){'*' if k == best else ' '}" for k in ks]
        print(f"{z:>4}x | {100*np.mean([r['noG'] for r in rr]):5.1f}% | " + " | ".join(f"{x:>11}" for x in cells))
    print("adaptive window used (median):", {z: int(np.median([r['adaptive'][2] or 31 for r in R if r['zoom'] == z])) for z in SIZES})
