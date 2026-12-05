"""Does the order of B and G matter? Dev pages, blurry photos (B is gated, so sharp photos are identical).
Orders: B->G, G->B (gate decided on the photo G returns), each with and without L (L always last).
usage: ECE253_L_DIR=<Tianyu's L folder> .venv/bin/python experiments/eval_order.py dev|test"""
import sys, os, glob, json, collections
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from modules import geometry, deblur
sys.path.insert(0, os.environ["ECE253_L_DIR"]); import illumination_local as L
LP = json.load(open(os.path.join(os.environ["ECE253_L_DIR"], "illumination_params.json")))["baseline_sauvola"]
split = sys.argv[1]
docs = {"dev": ["D01", "D02", "D05", "D06", "D09", "D10"], "test": ["D03", "D04", "D07", "D08", "D11", "D12"]}[split]
w = yaml.safe_load(open("configs/deblur_frozen.yaml"))
BP = {k: w["wiener"][k] for k in ("method", "psf", "sigma", "regularization", "boundary", "pad_width", "taper_width")}
TH = w["gate"]["threshold"]
GP = {"method": "lines", "lines": yaml.safe_load(open("configs/geometry_lines_frozen.yaml"))["lines"]}
fs = [f for f in sorted(glob.glob("data/photos/*/D*_blur.jpg")) if Path(f).stem[:3] in docs]
def B(a): return deblur.apply(a, BP)[0] if deblur.gate(a, threshold=TH) else a
def G(a):
    o, u, f = geometry.apply(a, GP); return a if (f or u.get("skipped")) else o
def job(f):
    pid = Path(f).stem; img = load_gray_float32(Path(f), 2000); ref = load_ground_truth(pid[:3])
    bg = G(B(img)); gb = B(G(img))
    return {"photo": pid, "B->G": ocr_scores(bg, ref), "G->B": ocr_scores(gb, ref),
            "B->G->L": ocr_scores(L.apply(bg, LP)[0], ref), "G->B->L": ocr_scores(L.apply(gb, LP)[0], ref)}
if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, fs)
    json.dump(R, open(f"results/geometry_lines/order_{split}.json", "w"), indent=0)
    cols = ["B->G", "G->B", "B->G->L", "G->B->L"]
    def agg(rows, c, k):
        by = collections.defaultdict(list)
        for r in rows: by[r["photo"][:3]].append(r[c][k])
        return 100 * np.mean([np.median(v) for v in by.values()])
    g = collections.defaultdict(list)
    for r in R: g["_".join(r["photo"].split("_")[1:3])].append(r)
    for k in ("cer_pt16", "cer"):
        print(f"\n{k:<14}" + " ".join(f"{c:>9}" for c in cols))
        for c in sorted(g, key=lambda c: (int(c.split('_')[0][1:]), c)) + ["ALL"]:
            rows = R if c == "ALL" else g[c]
            print(f"{c:<14}" + " ".join(f"{agg(rows, x, k):9.1f}" for x in cols))
