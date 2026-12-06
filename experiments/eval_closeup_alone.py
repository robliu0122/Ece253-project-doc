"""Close-up G used ALONE (instead of main G) at every text size, and on all 72 dev photos (B -> G)."""
import sys, os, glob, json, collections
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from harness.run_ocr import run_ocr
from modules import geometry_lines as GL, geometry_closeup as GC, deblur
from make_g_size_limits_figure import resize_text, FILES
from eval_big_text import visible_err
cfg = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
w = yaml.safe_load(open(ROOT / "configs/deblur_frozen.yaml"))
BP = {k: w["wiener"][k] for k in ("method", "psf", "sigma", "regularization", "boundary", "pad_width", "taper_width")}
DEV = ["D01", "D02", "D05", "D06", "D09", "D10"]
SIZES = [0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]

def size_job(arg):
    f, z = arg; a = resize_text(load_gray_float32(Path(f), 2000), z) if z != 1 else load_gray_float32(Path(f), 2000)
    ref = load_ground_truth(Path(f).stem[:3]); r = {"zoom": z, "noG": visible_err(run_ocr(a), ref)}
    o, u, fl = GL.apply(a, cfg); real = not fl and not u.get("skipped"); r["main"] = (visible_err(run_ocr(o), ref) if real else r["noG"], real)
    o, u, fl = GC.apply(a); r["closeup"] = (visible_err(run_ocr(o), ref) if not fl else r["noG"], not fl)
    return r

def dev_job(f):
    pid = Path(f).stem; a = load_gray_float32(Path(f), 2000); ref = load_ground_truth(pid[:3])
    if deblur.gate(a, threshold=w["gate"]["threshold"]): a = deblur.apply(a, BP)[0]
    r = {"photo": pid, "B": ocr_scores(a, ref)["cer_pt16"]}
    o, u, fl = GL.apply(a, cfg); r["main"] = r["B"] if (fl or u.get("skipped")) else ocr_scores(o, ref)["cer_pt16"]
    o, u, fl = GC.apply(a); r["closeup"] = r["B"] if fl else ocr_scores(o, ref)["cer_pt16"]
    return r

if __name__ == "__main__":
    devfs = [f for f in sorted(glob.glob(str(ROOT / "data/photos/*/D*.jpg"))) if Path(f).stem[:3] in DEV]
    with Pool(8) as p:
        S = p.map(size_job, [(f, z) for z in SIZES for f in FILES]); D = p.map(dev_job, devfs)
    json.dump({"sizes": S, "dev": D}, open(ROOT / "results/geometry_lines/closeup_alone.json", "w"))
    print("size | no G   | main G: err (straightened) | close-up alone: err (straightened)")
    for z in SIZES:
        rr = [r for r in S if r["zoom"] == z]
        f = lambda k: f"{100*np.mean([r[k][0] for r in rr]):5.1f}% ({sum(r[k][1] for r in rr):2d})"
        print(f"{z:>4}x | {100*np.mean([r['noG'] for r in rr]):5.1f}% | {f('main'):>26} | {f('closeup'):>26}")
    def agg(k, rows):
        by = collections.defaultdict(list)
        for r in rows: by[r["photo"][:3]].append(r[k])
        return 100 * np.mean([np.median(v) for v in by.values()])
    print(f"dev, all 72 (16 pt, after B): B only {agg('B', D):.1f}%  main G {agg('main', D):.1f}%  close-up alone {agg('closeup', D):.1f}%")
    for cond in ("a0", "a20", "a40"):
        rows = [r for r in D if f"_{cond}_" in r["photo"]]
        print(f"   {cond}: B {agg('B', rows):.1f}%  main {agg('main', rows):.1f}%  close-up {agg('closeup', rows):.1f}%")
