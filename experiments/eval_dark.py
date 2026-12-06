"""Very dark photos: scale brightness (x1, 0.3, 0.15, 0.07) + camera noise (sigma 1.5 grey levels) + 8-bit rounding,
on the 12 tilted dev photos. Does G still straighten, and how does OCR do? (visible-text error, as eval_big_text)."""
import sys, os, json
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from harness.run_ocr import run_ocr
from modules import geometry_lines as GL
from make_g_size_limits_figure import FILES
from eval_big_text import visible_err
cfg = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))["lines"]
LEVELS = [1.0, 0.3, 0.15, 0.07]

def darken(a, f, seed):
    rng = np.random.default_rng(seed)
    return (np.clip(np.rint(a * f * 255 + rng.normal(0, 1.5, a.shape)), 0, 255) / 255).astype(np.float32)

def job(arg):
    f, lv = arg; pid = Path(f).stem; ref = load_ground_truth(pid[:3])
    a = darken(load_gray_float32(Path(f), 2000), lv, hash(pid) % 1000)
    o, u, fl = GL.apply(a, cfg); real = not fl and not u.get("skipped")
    o2, u2, fl2 = GL.apply(a, {**cfg, "border_fill": "paper"}); real2 = not fl2 and not u2.get("skipped")
    return dict(photo=pid, level=lv, paper=float(np.percentile(a, 90) * 255), noG=visible_err(run_ocr(a), ref),
                G=visible_err(run_ocr(o), ref) if real else None, ok=bool(real),
                Gp=visible_err(run_ocr(o2), ref) if real2 else None, okp=bool(real2))

if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, [(f, l) for l in LEVELS for f in FILES])
    json.dump(R, open(ROOT / "results/geometry_lines/dark_photos.json", "w"), indent=0)
    print("brightness | paper grey | no G | G, white fill | G, paper-grey fill | straightened (white/paper)")
    for l in LEVELS:
        rr = [r for r in R if r["level"] == l]
        g = [r["G"] if r["ok"] else r["noG"] for r in rr]
        gp = [r["Gp"] if r["okp"] else r["noG"] for r in rr]
        print(f"x{l:<5} | {np.mean([r['paper'] for r in rr]):5.0f} | {100*np.mean([r['noG'] for r in rr]):5.1f}% | {100*np.mean(g):5.1f}% | {100*np.mean(gp):5.1f}% | {sum(r['ok'] for r in rr)}/12, {sum(r['okp'] for r in rr)}/12")
