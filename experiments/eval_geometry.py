"""Evaluate G variants after B (gated), optionally followed by L.
usage: .venv/bin/python experiments/eval_geometry.py dev|test '<variants json>' [--with-L [--L-rob]] [--brightness]
variants json: {"name": {geometry params}, ...}. Prints 16 pt / page CER by condition
(median per document, mean over documents) and saves per-photo rows to results/geometry_lines/.
L = Tianyu's Sauvola (local copy) until L lands in the repo: set ECE253_L_DIR to its folder.
"""
import sys, os, glob, json, collections
os.environ["OMP_THREAD_LIMIT"] = "1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, yaml
from multiprocessing import Pool
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from modules import geometry, deblur, brightness

split, VARS = sys.argv[1], json.loads(sys.argv[2])
WITH_L = "--with-L" in sys.argv
BRIGHT = "--brightness" in sys.argv   # frozen Dec 6: brightness step + noise-aware B gate
ROB_L = "--L-rob" in sys.argv   # Rob's L (modules/illumination.py, default normalized Sauvola), merged Dec 8
if WITH_L and ROB_L:
    from modules import illumination as L   # optional params, e.g. ECE253_ROB_L_PARAMS='{"method":"sauvola","window_size":85}'
    LP = json.loads(os.environ.get("ECE253_ROB_L_PARAMS", "null"))
elif WITH_L:
    sys.path.insert(0, os.environ["ECE253_L_DIR"]); import illumination_local as L
    LP = json.load(open(os.path.join(os.environ["ECE253_L_DIR"], "illumination_params.json")))["baseline_sauvola"]
docs = {"dev": ["D01", "D02", "D05", "D06", "D09", "D10"], "test": ["D03", "D04", "D07", "D08", "D11", "D12"]}[split]
w = yaml.safe_load(open("configs/deblur_frozen.yaml"))
BP = {k: w["wiener"][k] for k in ("method", "psf", "sigma", "regularization", "boundary", "pad_width", "taper_width")}
TH = w["gate"]["threshold"]
fs = [f for f in sorted(glob.glob("data/photos/*/D*.jpg")) if Path(f).stem[:3] in docs]

def job(f):
    pid = Path(f).stem; img = load_gray_float32(Path(f), 2000); ref = load_ground_truth(pid[:3])
    if BRIGHT: img = brightness.apply(img)[0]
    if deblur.gate(img, threshold=TH, noise_aware=BRIGHT): img, _, _ = deblur.apply(img, BP)
    row = {"photo": pid, "B": ocr_scores(img, ref)}
    if WITH_L: row["BL"] = ocr_scores(L.apply(img, LP)[0], ref)
    for name, gp in VARS.items():
        out, u, fail = geometry.apply(img, gp)
        row[name] = row["B"] if (fail or u.get("skipped")) else ocr_scores(out, ref)
        row[name + "_path"] = u.get("g_path"); row[name + "_fail"] = bool(fail)
        row[name + "_stretch"] = u.get("width_stretch")
        if WITH_L: row[name + "+L"] = ocr_scores(L.apply(out, LP)[0], ref)
    return row

if __name__ == "__main__":
    with Pool(8) as p: R = p.map(job, fs)
    tag = "_".join(VARS) + (("_Lrob" + ("_" + LP["method"] + str(LP.get("window_size", "")) if ROB_L and LP else "") if ROB_L else "_L") if WITH_L else "") + ("_bright" if BRIGHT else "")
    os.makedirs("results/geometry_lines", exist_ok=True)
    json.dump(R, open(f"results/geometry_lines/{split}_{tag}.json", "w"), indent=0)
    cols = ["B"] + (["BL"] if WITH_L else []) + [c for n in VARS for c in ([n] + ([n + "+L"] if WITH_L else []))]
    def agg(rows, c, k):
        by = collections.defaultdict(list)
        for r in rows: by[r["photo"][:3]].append(r[c][k])
        return 100 * np.mean([np.median(v) for v in by.values()])
    g = collections.defaultdict(list)
    for r in R: g["_".join(r["photo"].split("_")[1:])].append(r)
    for k in ("cer_pt16", "cer"):
        print(f"\n{k}: " + " ".join(f"{c[:14]:>14}" for c in cols))
        for cond in sorted(g, key=lambda c: (int(c.split("_")[0][1:]), c)) + ["ALL"]:
            rows = R if cond == "ALL" else g[cond]
            print(f"{cond:<18}" + " ".join(f"{agg(rows, c, k):14.1f}" for c in cols))
    for n in VARS:
        print(n, "paths", collections.Counter(r[n + "_path"] for r in R), "failed", sum(r[n + "_fail"] for r in R))
