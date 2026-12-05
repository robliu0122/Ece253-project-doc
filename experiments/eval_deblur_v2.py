"""B v2 experiment: per-strip blur strength. Dev pages only, blurry photos, pipeline B -> G.
usage: .venv/bin/python experiments/eval_deblur_v2.py dev '<variants json>'"""
import sys, os, glob, json, collections
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from modules import geometry, deblur_v2

split, VARS = sys.argv[1], json.loads(sys.argv[2])
docs = {"dev": ["D01", "D02", "D05", "D06", "D09", "D10"], "test": ["D03", "D04", "D07", "D08", "D11", "D12"]}[split]
G = yaml.safe_load(open("configs/geometry_lines_frozen.yaml")); GP = {"method": "lines", "lines": G["lines"]}
fs = [f for f in sorted(glob.glob("data/photos/*/D*_blur.jpg")) if Path(f).stem[:3] in docs]

def job(f):
    pid = Path(f).stem; img = load_gray_float32(Path(f), 2000); ref = load_ground_truth(pid[:3])
    row = {"photo": pid}
    for name, bp in VARS.items():
        out, u, _ = deblur_v2.apply(img, bp)
        g, gu, gf = geometry.apply(out, GP)
        row[name] = ocr_scores(out if (gf or gu.get("skipped")) else g, ref)
        row[name + "_sig"] = u["strip_sigma"]
    return row

if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, fs)
    json.dump(R, open(f"results/logs/gcheck/bv2_{split}_{'_'.join(VARS)}.json", "w"))
    def agg(rows, c, k="cer_pt16"):
        by = collections.defaultdict(list)
        for r in rows: by[r["photo"][:3]].append(r[c][k])
        return 100 * np.mean([np.median(v) for v in by.values()])
    g = collections.defaultdict(list)
    for r in R: g["_".join(r["photo"].split("_")[1:3])].append(r)
    print("16pt (B->G)  " + " ".join(f"{n:>9}" for n in VARS))
    for c in sorted(g) + ["ALL"]:
        rows = R if c == "ALL" else g[c]
        print(f"{c:<13}" + " ".join(f"{agg(rows, n):9.1f}" for n in VARS))
    print("page ALL     " + " ".join(f"{agg(R, n, 'cer'):9.1f}" for n in VARS))
